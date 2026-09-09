import json
import os.path
from copy import deepcopy
import torch
from PIL import Image
from typing import Literal
import numpy as np
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'bool'):
    np.bool = bool
if not hasattr(np, 'object'):
    np.object = object
import functools

from lightning.pytorch.trainer import Trainer

from eval_utils import init_trainer_config, euler2rotm, rotm2euler
# from robovlms.train.base_trainer import BaseTrainer
# from robovlms.utils.model_utils import build_tokenizer
# from robovlms.data.datamodule.gr_datamodule import GRDataModule
# from robovlms.data.data_utils import get_text_function
# from robovlms.data.data_utils import (
#     preprocess_image,
#     get_prompt_builder,
#     tcp_to_world_frame,
# )
# from robovlms.model.policy_head.action_tokenizer import ActionTokenizer
# from robovlms.data.data_utils import unnoramalize_action
from queue import Queue
from pathlib import Path

# emu3
from transformers import AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
from transformers.generation import LogitsProcessorList, PrefixConstrainedLogitsProcessor, UnbatchedClassifierFreeGuidanceLogitsProcessor
import sys
# sys.path.append("/data/user/wsong890/user68/project/UniVLA/reference/Emu3")
sys.path.append(str(Path(__file__).absolute().parents[3] / "Emu3"))
from emu3.sampling import get_mask_chedule
from emu3.mllm import Emu3Tokenizer, Emu3ForCausalLM, Emu3Processor
from emu3.mllm import Emu3MoE
from emu3.mllm.modeling_emu3 import (
    apply_rotary_pos_emb,
    attn_mask_image_blocks_bidir_after_second,
    build_blockwise_attn_mask as emu3_build_blockwise_attn_mask,
    build_blockwise_attn_mask_v3,
    repeat_kv,
)
from transformers import LogitsProcessor
import time
import math

# The ReMDM loop sampler is shared with the LIBERO evaluation.
sys.path.append(str(Path(__file__).absolute().parents[1] / "libero"))
from remdm_sampler import (
    aged_lowconf_remask_positions,
    band_confidence_bias,
    challenger_remask_positions,
    deferred_eoa_positions,
    drop_remask_positions,
    loop_remask_positions,
    quota_preserving_forced_mask,
)
# Self-rewarding SMC particle bookkeeping (arXiv:2602.01849).
from smc_sampler import (
    smc_commit_log_prob,
    smc_effective_sample_size,
    smc_resample_indices,
)
class ActionIDConstraintLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        """
        :param allowed_token_ids: 允许的token ID列表
        """
        self.allowed_token_ids = allowed_token_ids

    def __call__(self, input_ids, scores):
        # 创建掩码：允许的token位置为True，其他为False
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if mask.ndim == 1:
            mask[self.allowed_token_ids] = True
        else:
            mask[:, self.allowed_token_ids] = True
        
        # 将不允许的token概率设为负无穷
        scores[~mask] = -float("inf")
        return scores

class EmuVLAModel:   # 输出仅action, 标准自回归生成
    def __init__(self,emu_hub,vq_hub,vision_hub,device,raw_calvin=True,use_jacobi_generate=False,action_tokenizer_path=None):
        self.emu_hub = emu_hub
        self.vq_hub = vq_hub
        self.vision_hub = vision_hub
        self.device = device
        self.raw_calvin = raw_calvin
        self.action_tokenizer_path = action_tokenizer_path

        # vllm
        self.vllm_accelerator = False
        ## hard code here
        self.window_size = 2
        self.predict_action_frames = 10
        self.normalize_action = True
        self.video_mode = True
        # load model and tokenizer
        self.init_config(device=device)
        self.action_space = "continuous"
        self.image_processor.min_pixels = 80 * 80

        self.predict_frames = 1
        self.context_frames = 1
        self.action_dim = 7
        self.diffusion_steps = 30
        self.classifier_free_guidance = 1.0
        self.target_length = 800

        # flow matching
        # self.use_gripper = True
        # self.use_fast = False
        # self.use_one_step = True

        self.use_gripper = True
        self.use_fast = True
        self.use_one_step = False
        self.boa_token_id = 151844
        self.eoa_token_id = 151845
        self.boi_token_id = 151852
        self.bos_token_id = 151849
        self.bov_token_id = 151854
        self.eof_token_id = 151847
        self.eoi_token_id = 151853
        self.eol_token_id = 151846
        self.eos_token_id = 151850
        self.eov_token_id = 184621
        self.img_token_id = 151851
        self.use_jacobi_generate=use_jacobi_generate
        self.inference_time=[]

        self.kwargs = dict(
            mode='VLA',
            padding="longest",
        )
        if self.use_fast:
            if self.vllm_accelerator:
                pass
            else:
                self.GENERATION_CONFIG = GenerationConfig(
                    pad_token_id=self.model.config.pad_token_id,
                    bos_token_id=self.model.config.bos_token_id,
                    eos_token_id=self.eoa_token_id,
                    do_sample=False,
                )
        
        else:
            self.GENERATION_CONFIG = GenerationConfig(
                use_cache=True,
                eos_token_id=self.model.config.eos_token_id,
                pad_token_id=self.model.config.pad_token_id,
                max_new_tokens=800, # hard code here
                do_sample=True,
                top_k=2048,
                temperature=0.8,
            )


    def init_config(self, device):
        
        if self.vllm_accelerator:
            from vllm import LLM, SamplingParams, TokensPrompt
            self.tokenizer = Emu3Tokenizer.from_pretrained(
                self.vq_hub,
                model_max_length=2000,
                padding_side="right",
                use_fast=False,
            )
            self.model = LLM(
                model=self.emu_hub,
                skip_tokenizer_init=True,
                trust_remote_code=True,
                dtype='bfloat16',
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                disable_log_stats=False,
                enable_chunked_prefill=True,
                max_seq_len_to_capture=2000,
                gpu_memory_utilization=0.8,
            )
        else:
            self.model = Emu3MoE.from_pretrained(
                self.emu_hub,
                torch_dtype=torch.bfloat16,
                attn_implementation=None,
                trust_remote_code=True,
            )
            self.model.to(device).eval()

            self.tokenizer = Emu3Tokenizer.from_pretrained(
                self.vq_hub,
                model_max_length=self.model.config.max_position_embeddings,
                padding_side="right",
                use_fast=False,
            )
        self.image_processor = AutoImageProcessor.from_pretrained(self.vision_hub, trust_remote_code=True)
        self.image_tokenizer = AutoModel.from_pretrained(self.vision_hub, trust_remote_code=True).to(device).eval()
        self.processor = Emu3Processor(self.image_processor, self.image_tokenizer, self.tokenizer)

        # fast tokenization
        if self.action_tokenizer_path is not None:
            fast_path = self.action_tokenizer_path
        elif self.normalize_action:
            fast_path = '/mnt/storage/users/liangyiwen/projects/ud-vla-fix-attn/pretrain/fast_calvin_abcd_a10_s50'
        else:
            fast_path = '/mnt/storage/users/liangyiwen/projects/ud-vla-fix-attn/pretrain/fast_calvin_abcd_a10_s50'

        self.action_tokenizer = AutoProcessor.from_pretrained(fast_path, trust_remote_code=True)

        self.rgb_list = []
        self.hand_rgb_list = []
        self.action_hist_list = []
        self.rollout_step_counter = 0

        self.vision_queue = Queue(maxsize=self.window_size)
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)

    def add_image(self, image):
        if self.vision_queue.full():
            self.vision_queue.get()
        self.vision_queue.put(image)
    
    def get_history(self):
        return list(self.vision_queue.queue) 

    def add_action(self, action):
        if self.action_queue.full():
            self.action_queue.get()
        self.action_queue.put(action)
    
    def get_action_history(self):
        return list(self.action_queue.queue)

    def step(self, obs, goal):
        """Step function."""
        # preprocess observation
        torch.set_printoptions(threshold=2000)

        image_code, gripper_code = self.preprocess(obs, goal, self.action_space)

        input_dict = dict()
        prompt,neg_prompt = goal, ""

        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None
        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')

        if self.video_mode:
            kwargs = dict(
                    mode='VLA_Video',
                    padding="longest",
                )
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **kwargs)
        else:
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **self.kwargs)
            neg_inputs = self.processor.video_process(text=neg_prompt, video_tokens=video_code, gripper_tokens=gripper_code, context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt",**self.kwargs)
        
        if self.video_mode:
            # print("pos_inputs:", pos_inputs)
            self.add_image(pos_inputs)
            # 获取历史图像和动作
            history = self.get_history()
            action_history = self.get_action_history()

            # 初始化输入ID、token类型ID和attention mask
            all_input_ids = []
            all_token_type_ids = []
            all_attention_mask = []

            # Add text
            all_input_ids.append(text_tokens['input_ids'])
            all_token_type_ids.append(text_tokens['token_type_ids'])
            all_attention_mask.append(text_tokens['attention_mask'])

            # 遍历历史图像
            for i in range(len(history)):
                img_input_ids = history[i]['input_ids']
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                # print(f"img_input_ids{i}:{img_input_ids}")

                # 对应的动作
                if i < len(action_history):
                    act_input_ids = action_history[i]
                    # print(f"act_input_ids{i}:{act_input_ids}")
                    
                    # 动作的token_type_ids和attention_mask分别填充为全0和全1
                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)
                    
                    # 交替添加图像和动作数据
                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    # 若没有对应的动作，添加图像数据
                    all_input_ids.append(img_input_ids)
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)
            # 拼接所有的input_ids、token_type_ids和attention_mask
            concatenated_input_ids = torch.cat(all_input_ids, dim=1)
            concatenated_token_type_ids = torch.cat(all_token_type_ids, dim=1)
            concatenated_attention_mask = torch.cat(all_attention_mask, dim=1)
            
            # 更新pos_inputs
            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = concatenated_input_ids
            final_inputs['token_type_ids'] = concatenated_token_type_ids
            final_inputs['attention_mask'] = concatenated_attention_mask
        else:
            final_inputs = pos_inputs

        if self.use_fast: 
            last_token_id = self.tokenizer.pad_token_id - 1#151643-1
            allowed_token_ids = list(range(last_token_id - self.action_tokenizer.vocab_size + 1, last_token_id + 1)) + [self.eoa_token_id]
            action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            # print("last_token_id:",last_token_id)
            # print("self.action_tokenizer.vocab_size:",self.action_tokenizer.vocab_size)
            with torch.no_grad():
                if self.vllm_accelerator:
                    print("use vllm")
                    from vllm import LLM, SamplingParams, TokensPrompt
                    self.GENERATION_CONFIG = SamplingParams(
                        temperature=0.0,            # Set to 0 for deterministic behavior (do_sample=False equivalent)
                        top_p=1.0,                  # No probability filtering
                        top_k=-1,                   # No token count limiting
                        max_tokens=50,             # Maximum tokens to generate
                        stop_token_ids=[self.eoa_token_id],  # End generation at this token
                        skip_special_tokens=False,  # Keep special tokens
                        logits_processors=[action_id_processor],
                    )
                    input_ids_list = final_inputs.input_ids.detach().cpu().tolist()[0]
                    inputs = TokensPrompt(prompt_token_ids=input_ids_list)
                    # print("inputs:", inputs)
                    outputs = self.model.generate(inputs,self.GENERATION_CONFIG)
                    token_ids_tuple = outputs[0].outputs[0].token_ids
                    # print("token_ids_tuple:", token_ids_tuple)
                    token_ids_list = list(token_ids_tuple)
                    outputs = torch.tensor([token_ids_list], dtype=torch.long)
                elif self.use_jacobi_generate:
                    # print("not use vllm")
                    # print("final_inputs.input_ids:", final_inputs.input_ids)
                    # print("final_inputs.attention_mask:", final_inputs.attention_mask)
                    #记录时间 
                    start = time.perf_counter()
                    outputs = self.model.generate_jacobi_kv(
                        final_inputs.input_ids.to(self.device),
                        max_new_tokens=70,
                        max_iter=70,
                        attention_mask=final_inputs.attention_mask.to(self.device),
                        eos_token=self.eoa_token_id,
                    )
                    end = time.perf_counter()
                    elapsed = end - start
                    # print("converge_step:", outputs["converge_step"])

                    outputs = outputs["output_token_ids"]#
                    speed = (outputs.shape[1])/elapsed
                    self.inference_time.append(speed)
                    # print("speed:", speed)
                    # print("outputs:", outputs)
                else:
                    # print("not use vllm")
                    # print("final_inputs.input_ids:", final_inputs.input_ids)
                    # print("final_inputs.attention_mask:", final_inputs.attention_mask)
                    start = time.perf_counter()
                    outputs = self.model.generate(
                        final_inputs.input_ids.to(self.device),
                        self.GENERATION_CONFIG,
                        max_new_tokens=100,
                        logits_processor=[action_id_processor],
                        attention_mask=final_inputs.attention_mask.to(self.device),
                    )
                    end = time.perf_counter()
                    elapsed = end - start
                    speed = (outputs.shape[-1]-final_inputs.input_ids.shape[-1])/elapsed
                    self.inference_time.append(speed)
                    print("speed:", speed)
                    # print("outputs:", outputs)
            # omit the eoa token
            
            if self.vllm_accelerator:
                orig_outputs = outputs
                outputs = outputs[:, :-1]
            elif self.use_jacobi_generate:
                eoa_token_index=torch.where(outputs==self.eoa_token_id)[1]
                # print("eoa_token_index:", eoa_token_index)
                if len(eoa_token_index) > 0:
                    eoa_token_index = eoa_token_index[0]
                    orig_outputs = outputs[:, :eoa_token_index+1]
                    outputs = outputs[:, :eoa_token_index]
                else:
                    orig_outputs = outputs
                    outputs = outputs
                # print("outputs:", outputs)

            else:
                # print("outputs:", outputs)
                orig_outputs = outputs[:, final_inputs.input_ids.shape[-1]:]#action+eoa
                outputs = outputs[:, final_inputs.input_ids.shape[-1]:-1]
            # print("outputs:", outputs)
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            # print("processed_outputs:", processed_outputs)
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )
            # print("action_outputs:", action_outputs)
            action = torch.from_numpy(action_outputs[0])
            # print("action:", action)
            if self.video_mode:
                # print("use video_mode")
                # print("orig_outputs:", orig_outputs)
                self.add_action(orig_outputs.detach().cpu())

        else:
            # logits_processor
            h = pos_inputs.video_size[:, 0]
            w = pos_inputs.video_size[:, 1]
            t = pos_inputs.video_size[:, 2]
            constrained_fn = self.processor.build_prefix_constrained_fn_video(h, w, t)
            logits_processor = LogitsProcessorList([
                UnbatchedClassifierFreeGuidanceLogitsProcessor(
                    self.classifier_free_guidance,
                    self.model,
                    unconditional_ids=neg_inputs.input_ids.to(self.device),
                ),
                PrefixConstrainedLogitsProcessor(
                    constrained_fn,
                    num_beams=1,
                ),
            ])
            # model inference
            with torch.no_grad():
                worldmodel_outputs = self.model.generate(
                            pos_inputs.input_ids.to(self.device),
                            self.GENERATION_CONFIG,
                            logits_processor=logits_processor,
                            attention_mask=pos_inputs.attention_mask.to(self.device),
                        )   
                # worldmodel_outputs = pos_inputs.input_ids.to(self.device)
                padding = torch.full((1, self.target_length - worldmodel_outputs.shape[1]), self.model.config.pad_token_id, dtype=worldmodel_outputs.dtype).to(worldmodel_outputs.device)
                worldmodel_outputs = torch.cat([worldmodel_outputs, padding], dim=1)        
                action_outputs = self.model.generate_action(
                        outputs = worldmodel_outputs,
                        sample_steps = self.diffusion_steps,
                        frames = self.predict_action_frames,
                        action_dim = self.action_dim,
                    )    
            action = action_outputs[0].detach().cpu()

        self.rollout_step_counter += 1

        if self.normalize_action:
            action = self.unnormalize_action(action)

        if action.ndim >= 2:
            action[..., -1] = torch.where(action[..., -1] > 0, 1, -1)
        else:
            action[-1] = 1 if action[-1] > 0 else -1

        if self.use_one_step:
            # only one step
            action_pred = np.array(action[0].to(torch.float32))
        else:
            # action chunk
            action_pred = np.array(action.to(torch.float32))
        # print(f"step {self.rollout_step_counter} action {action_pred}")
        return action_pred

    def unnormalize_action(self, action):
        # partial
        # action_high = torch.tensor([
        #     0.68240000006824,
        #     0.5500000000549998,
        #     0.5940000000593999,
        #     0.4292000000429199,
        #     0.40320000004032,
        #     0.9996000000999599,
        #     0.9996000000999599
        # ], dtype=action.dtype, device=action.device)
        # action_low = torch.tensor([
        #     -0.70240000007024,
        #     -0.56760000005676,
        #     -0.430000000043,
        #     -0.42280000004228,
        #     -0.45240000004524006,
        #     -1.0000000001,
        #     -1.0000000001
        # ], dtype=action.dtype, device=action.device)

        # ABC
        # action_high = torch.tensor([
        #     0.68480000006848,
        #     0.5612000000561199,
        #     0.5952000000595199,
        #     0.4340000000433999,
        #     0.42280000004228,
        #     0.9996000000999599,
        #     0.9996000000999599
        # ], dtype=action.dtype, device=action.device)
        
        # action_low = torch.tensor([
        #     -0.7080000000708,
        #     -0.57840000005784,
        #     -0.43320000004332004,
        #     -0.42760000004276,
        #     -0.47640000004764005,
        #     -1.0000000001,
        #     -1.0000000001
        # ], dtype=action.dtype, device=action.device)

        # ABCD
        action_high = torch.tensor([
            0.67640000006764,
            0.5560000000555998,
            0.5944000000594398,
            0.42640000004264,
            0.41200000004119985,
            0.9996000000999599,
            0.9996000000999599
        ], dtype=action.dtype, device=action.device)
        
        action_low = torch.tensor([
            -0.69960000006996,
            -0.57760000005776,
            -0.4336000000433601,
            -0.42320000004232006,
            -0.46520000004652007,
            -1.0000000001,
            -1.0000000001
        ], dtype=action.dtype, device=action.device)
        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action

    def preprocess(self, obs, lang, mode="continuous"):
        # preprocess image
        # The step() offload parks the vision tokenizer on CPU during the
        # denoise loop; bring it back for this step's encode.
        self.image_tokenizer = self.image_tokenizer.to(self.device)
        image = obs["rgb_obs"]["rgb_static"]
        image = Image.fromarray(image)
        image_x = self.image_processor(image, return_tensors="pt")["pixel_values"].cuda()
        image_code = self.image_tokenizer.encode(image_x)
        # print("image_code,shape:",image_code.shape)
        
        gripper_x = None
        if "rgb_gripper" in obs["rgb_obs"]:
            gripper = obs["rgb_obs"]["rgb_gripper"]
            gripper = Image.fromarray(gripper)
            gripper = gripper.resize((80, 80))
            gripper_x = self.image_processor(gripper, return_tensors="pt")["pixel_values"].cuda()
            gripper_code = self.image_tokenizer.encode(gripper_x)

        return (
            image_code,
            gripper_code,
        )

    def reset(self):

        self.rgb_list = []
        self.hand_rgb_list = []
        self.rollout_step_counter = 0
        self.action_hist_list = []

        while not self.vision_queue.empty():
            self.vision_queue.get()
        while not self.vision_gripper_queue.empty():
            self.vision_gripper_queue.get()
        while not self.action_queue.empty():
            self.action_queue.get()




class EmuVLAModel_i_ia_dis(EmuVLAModel):
    def __init__(self,emu_hub,vq_hub,vision_hub,device,raw_calvin=True,use_jacobi_generate=False,window_size=1,use_mutil_maxnewtokens=False,**kwargs):
        super().__init__(
            emu_hub,
            vq_hub,
            vision_hub,
            device,
            raw_calvin,
            use_jacobi_generate,
            action_tokenizer_path=kwargs.get("action_tokenizer"),
        )
        self.window_size=window_size
        
        torch.set_printoptions(threshold=2000)
        self.vision_queue = Queue(maxsize=self.window_size)  
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)
        self.use_mutil_maxnewtokens=use_mutil_maxnewtokens
        self.max_new_tokens=kwargs.get("max_new_tokens",747+70)
        self.predict_action_frames=kwargs.get("action_chunk",10)
        self.steps=kwargs.get("steps",72)
        self.debug_image=kwargs.get("debug_image",False)
        # self.debug_image=True
        self.count=0
        self.use_kv_cache=kwargs.get("use_kv_cache",True)
        self.kv_cache_hits=0
        self.kv_cache_misses=0
        self.kv_cache_prefix_tokens=0
        self.kv_cache_suffix_tokens=0
        print("self.window_size:",self.window_size)
        print("self.predict_action_frames:",self.predict_action_frames)
        print("self.max_new_tokens:",self.max_new_tokens)
        print("self.use_mutil_maxnewtokens:",self.use_mutil_maxnewtokens)
        print("self.use_jacobi_generate:",self.use_jacobi_generate)
        print("self.steps:",self.steps)
        print("debug_image",self.debug_image)
        print("use_kv_cache:",self.use_kv_cache)


    @torch.inference_mode()
    def step(self, obs, goal):
        """Step function."""
        # preprocess observation
        if self.debug_image:
            image = obs["rgb_obs"]["rgb_static"]
            image = Image.fromarray(image)
            image.save(f"./log/image_origin/obs_{self.count:03d}.jpg")
            # self.count+=1
        image_code, gripper_code = self.preprocess(obs, goal, self.action_space)

        # input_dict = dict()
        prompt,neg_prompt = goal, ""

        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None

        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')

        if self.video_mode:
            kwargs = dict(
                    mode='VLA_Video',
                    padding="longest",
                )
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **kwargs) # 我还是没懂，这里的video和grip是怎么拼接起来的？  
        else:
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **self.kwargs)
            neg_inputs = self.processor.video_process(text=neg_prompt, video_tokens=video_code, gripper_tokens=gripper_code, context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt",**self.kwargs)
        
        if self.video_mode:
            self.add_image(pos_inputs)
            
            # 获取历史图像和动作
            history = self.get_history()
            action_history = self.get_action_history()

            # 初始化输入ID、token类型ID和attention mask
            all_input_ids = []
            all_token_type_ids = []
            all_attention_mask = []

            # Add text
            all_input_ids.append(text_tokens['input_ids'])
            all_token_type_ids.append(text_tokens['token_type_ids'])
            all_attention_mask.append(text_tokens['attention_mask'])

            # 遍历历史图像
            for i in range(len(history)):
                # print("len(history):",len(history))
                img_input_ids = history[i]['input_ids']#自带boa
                # print("img_input_ids.shape:", img_input_ids.shape)
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                if i==0 :#i2ia 第一个i不需要添加boa_token在最后
                    img_input_ids=img_input_ids[:,:-1]
                    img_token_type_ids=img_token_type_ids[:,:-1]
                    img_attention_mask=img_attention_mask[:,:-1]

                
                # 对应的动作
                if i>0 and i < len(action_history)+1 and self.vision_queue.maxsize > 1:
                    print("len(action_history):",len(action_history))
                    # print("action_history[i-1]:",action_history[i-1])
                    act_input_ids = action_history[i-1]
                    
                    # 动作的token_type_ids和attention_mask分别填充为全0和全1
                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)
                    
                    # 交替添加图像和动作数据
                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    # 若没有对应的动作，添加图像数据
                    all_input_ids.append(img_input_ids)
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)
            # all_input_ids.append(img_input_ids)
            # all_token_type_ids.append(img_token_type_ids)
            # all_attention_mask.append(img_attention_mask)
            # 拼接所有的input_ids、token_type_ids和attention_mask
            concatenated_input_ids = torch.cat(all_input_ids, dim=1)
            concatenated_token_type_ids = torch.cat(all_token_type_ids, dim=1)
            concatenated_attention_mask = torch.cat(all_attention_mask, dim=1)
            
            # 更新pos_inputs
            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = concatenated_input_ids
            # print("final_inputs['input_ids']:", final_inputs['input_ids'])
            final_inputs['token_type_ids'] = concatenated_token_type_ids
            final_inputs['attention_mask'] = concatenated_attention_mask
        else:
            final_inputs = pos_inputs

        if self.use_fast: 
            last_token_id = self.tokenizer.pad_token_id - 1#150618->151642
            # allowed_token_ids = list(range(last_token_id - self.action_tokenizer.vocab_size, last_token_id + 1)) + [self.eoa_token_id]
            allowed_action_token_ids=list(range(last_token_id - self.action_tokenizer.vocab_size + 1, last_token_id + 1)) + [self.eoa_token_id]
            # allowed_image_token_ids = list(range(self.tokenizer.pad_token_id+1 , self.tokenizer.pad_token_id+1 + 32768))+\
            # [self.boi_token_id,self.eoi_token_id,self.img_token_id,self.eof_token_id]+\
            # [16, 9, 15,17, 20]
            allowed_image_token_ids = list(range(151854 , 184622))+\
            [self.img_token_id,self.eof_token_id]+\
            [16, 9, 15,17, 20]

            # action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            mask_schedule = get_mask_chedule("cosine")
            temperature=1
            seq_len=747+70
            uncond_input_ids = None
            mask_token_id=151848
            top_k=None
            input_ids_gen = make_mask(history[0]['input_ids'], mask_token_id,mask_begin=151852,mask_end=151853,new_action_len=70).to(self.device)  # 图像部分全部都mask! 
            # print("input_ids.shape:",final_inputs['input_ids'].shape)
            # print("input_ids_gen.shape:",input_ids_gen.shape)
            prefix_input_ids=final_inputs['input_ids'].to(self.device)

            kv_cache = prepare_denoise_kv_cache(self.model, prefix_input_ids) if self.use_kv_cache else None
            if kv_cache is not None:
                self.kv_cache_hits += 1
                self.kv_cache_prefix_tokens += kv_cache['cached_prefix_input_ids'].shape[1]
            elif self.use_kv_cache:
                self.kv_cache_misses += 1

            with torch.no_grad():
                generator = torch.Generator(device=self.device).manual_seed(42)
                # print("not use vllm")
                # print("final_inputs.input_ids:", final_inputs.input_ids)
                # print("final_inputs.attention_mask:", final_inputs.attention_mask)
                #记录时间 
                start = time.perf_counter()
                total_steps=self.steps
                eoa_index=None
                for step in range(total_steps):
                    ratio = 1.0 * (step + 1) / total_steps
                    noise_schedule = mask_schedule
                    if kv_cache is not None:
                        input_ids = torch.cat([kv_cache['bridge_input_ids'], input_ids_gen], dim=1).to(self.device)
                        kv_attention_mask = _cached_suffix_attention_mask(self.model, kv_cache['cached_prefix_input_ids'], input_ids)
                        self.kv_cache_suffix_tokens += input_ids.shape[1]
                    else:
                        input_ids=torch.cat([prefix_input_ids,input_ids_gen],dim=1).to(self.device)
                        kv_attention_mask = None
                    input_ids, input_ids_gen, temperature, sampled_ids = denoise(
                        self.model, 
                        input_ids, 
                        input_ids_gen,
                        # uncond_input_ids,
                        # uncond_prefix, 
                        None, 
                        # config,
                        generator, 
                        ratio, 
                        mask_token_id, 
                        noise_schedule, 
                        seq_len,
                        temperature,
                        allowed_action_token_ids,
                        allowed_image_token_ids,
                        past_key_values=kv_cache['past_key_values'] if kv_cache is not None else None,
                        cached_prefix_input_ids=kv_cache['cached_prefix_input_ids'] if kv_cache is not None else None,
                        kv_attention_mask=kv_attention_mask,
                        )
                outputs = sampled_ids
                # print("outputs:",outputs)
        
                end = time.perf_counter()
                elapsed = end - start
                # print("converge_step:", outputs["converge_step"])

                # outputs = outputs["output_token_ids"]#
                    # print("outputs.shape:", outputs.shape)
                speed = (outputs.shape[-1])/elapsed
                # print("speed:", speed)#token/s
                self.inference_time.append(speed)
  
            # omit the eoa token
           
        
            eoa_token_index=torch.where(outputs==self.eoa_token_id)[1]
            if len(eoa_token_index) > 0:
                orig_outputs = outputs[:, :eoa_token_index[0]+1].clone()
                outputs = outputs[:, :eoa_token_index[0]+1]
                # print("outputs:",outputs)
            else:
                print("find no eoa")
                orig_outputs = outputs.clone()
                outputs = outputs
  
            boa_index=torch.where(outputs==torch.tensor(self.boa_token_id,dtype=outputs.dtype))#"boa_token_id": 151844,
            eoa_index=torch.where(outputs==torch.tensor(self.eoa_token_id,dtype=outputs.dtype))#"eoa_token_id": 151845,
            if self.debug_image:
                img_index=torch.where(outputs==torch.tensor(self.img_token_id,dtype=outputs.dtype))
                eof_index=torch.where(outputs==torch.tensor(self.eof_token_id,dtype=outputs.dtype))
                image_1=outputs[:,img_index[1][0]+1:eof_index[1][0]]-self.bov_token_id
                # image_2=outputs[:,img_index[1][1]+1:eof_index[1][1]]-self.bov_token_id
                # print("image_1:",image_1)
                # print("image_2:",image_2)
                image_1=image_1.view(-1, 25,25)
                recon = self.image_tokenizer.decode(image_1)
                # image_2_text = self.image_tokenizer.decode(image_2)
                # recon = recon.view(-1, 25,25)
                recon_images = self.image_processor.postprocess(recon)["pixel_values"]
                for idx, im in enumerate(recon_images):
                    im.save(f"./log/image_dis/image_dis_{self.count:03d}.jpg")
                    self.count+=1



            # print("boa_index:", boa_index)
            # print("eoa_index:", eoa_index)
            # print("outputs:", outputs)
            # print("outputs.shape:", outputs.shape)
            if len(eoa_index[1])>0:
                # print("boa_index:",boa_index)
                outputs=outputs[:,boa_index[1][0]+1:eoa_index[1][0]]
                orig_outputs=orig_outputs[:,boa_index[1][0]+1:eoa_index[1][0]+1]#保留 eoa 去掉boa，因为图像token结束自带一个boa
            else:
                print("find no eoa")
                outputs=outputs[:,boa_index[1][0]+1:]
                # orig_outputs=orig_outputs[:,boa_index[1][0]+1:]#保留 eoa
                # 创建一个（1，10，7）的numpy，值为0
                # action_tensor = np.zeros((1,10,7),dtype=np.float32)
                # action_token_ids = self.action_tokenizer(action_tensor)
                orig_outputs = torch.cat([outputs, torch.tensor(self.eoa_token_id,dtype=outputs.dtype,device=outputs.device).view(1,1)], dim=1)
            
            if outputs.shape[-1] > 70:
                print("outputs:", outputs)
            # print("outputs:", outputs)
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )#[1,10,7]
            action = torch.from_numpy(action_outputs[0])
            # if torch.all(action == 0): 
            #     action_tensor = np.zeros((1,10,7),dtype=np.float32)
            #     action_token_ids = self.action_tokenizer(action_tensor)
            #     orig_outputs = torch.cat(
            #         [torch.as_tensor(action_token_ids,dtype=orig_outputs.dtype),
            #           torch.tensor(self.eoa_token_id,dtype=orig_outputs.dtype).view(1,1)], 
            #           dim=1)

            # print("action:", action)
            if self.video_mode:
                self.add_action(orig_outputs.detach().cpu())

    

        self.rollout_step_counter += 1

        if self.normalize_action:
            action = self.unnormalize_action(action)

        if action.ndim >= 2:
            action[..., -1] = torch.where(action[..., -1] > 0, 1, -1)
        else:
            action[-1] = 1 if action[-1] > 0 else -1

        if self.use_one_step:
            # only one step
            action_pred = np.array(action[0].to(torch.float32))
        else:
            # action chunk
            action_pred = np.array(action.to(torch.float32))
        # print(f"step {self.rollout_step_counter} action {action_pred}")
        return action_pred
    
    
def _mask_by_random_topk_impl(
    mask_len,
    probs,
    temperature=1.0,
    generator=None,
    force_lowest_mask=None,
    transition_stats=None,
    confidence_bias=None,
):
    confidence = log(probs) + temperature * gumbel_noise(probs, generator=generator)
    if confidence_bias is not None:
        # Committed positions carry log(finfo.max) ~ 88 nats, so a bounded
        # bias only reorders the still-masked candidates.
        confidence = confidence + confidence_bias.to(
            device=confidence.device, dtype=confidence.dtype
        )
    sorted_confidence = torch.sort(confidence, dim=-1).values
    cut_off = torch.gather(sorted_confidence, 1, mask_len.long())
    baseline_masking = confidence < cut_off

    if force_lowest_mask is None:
        return baseline_masking
    if not isinstance(force_lowest_mask, torch.Tensor):
        raise TypeError("force_lowest_mask must be a torch.Tensor")
    if force_lowest_mask.dtype != torch.bool:
        raise TypeError("force_lowest_mask must have boolean dtype")
    if force_lowest_mask.shape != probs.shape:
        raise ValueError("force_lowest_mask must have the same shape as probs")
    if force_lowest_mask.device != probs.device:
        raise ValueError("force_lowest_mask must be on the same device as probs")
    # Use the same Gumbel draw as the legacy path, but rank forced EOA
    # candidates ahead of every ordinary mask candidate.  The pure helper
    # selects exactly mask_len positions, so deferral displaces ordinary masks
    # rather than adding schedule debt.
    masking = quota_preserving_forced_mask(
        confidence,
        mask_len,
        force_lowest_mask,
    )
    # Preserve the exact legacy result for SMC rows that sampled no EOA, even
    # when another row in the same batch activates forced ranking.
    forced_rows = force_lowest_mask.any(dim=-1, keepdim=True)
    masking = torch.where(forced_rows, masking, baseline_masking)
    if transition_stats is not None:
        prevented_commit = force_lowest_mask & masking & ~baseline_masking
        quota_overflow = force_lowest_mask & ~masking
        transition_stats['eoa_deferred'] = (
            transition_stats.get('eoa_deferred', 0) + prevented_commit.sum()
        )
        transition_stats['eoa_quota_overflow'] = (
            transition_stats.get('eoa_quota_overflow', 0)
            + quota_overflow.sum()
        )
    return masking


def mask_by_random_topk(
    mask_len,
    probs,
    temperature=1.0,
    generator=None,
    force_lowest_mask=None,
    transition_stats=None,
    confidence_bias=None,
):
    return _mask_by_random_topk_impl(
        mask_len,
        probs,
        temperature=temperature,
        generator=generator,
        force_lowest_mask=force_lowest_mask,
        transition_stats=transition_stats,
        confidence_bias=confidence_bias,
    )

def denoise(
    model, 
    input_ids,
    input_ids_gen, 
    # uncond_input_ids, 
    # uncond_prefix, 
    attention_mask, 
    # config, 
    generator, 
    ratio, 
    mask_token_id, 
    noise_schedule, 
    seq_len=747+70, 
    temperature=1,
    allowed_action_token_ids=None,
    allowed_image_token_ids=None,
    past_key_values=None,
    cached_prefix_input_ids=None,
    kv_attention_mask=None,
):
    # eoa_index=None,
    # step: int = 0,   # [DEBUG] kv-cache
    # if uncond_input_ids is not None and config.training.guidance_scale > 0:
    #     uncond_input_ids = torch.cat(
    #         [uncond_prefix, input_ids[:, config.dataset.preprocessing.max_seq_length + 1:]], dim=1)
    #     model_input = torch.cat([input_ids, uncond_input_ids])
    #     cond_logits, uncond_logits = forward(model, model_input, attention_mask=attention_mask).chunk(2)
    #     logits = (1 + config.training.guidance_scale) * cond_logits - config.training.guidance_scale * uncond_logits
    #     logits = logits[:, -(seq_len + 1):-1, config.model.showo.llm_vocab_size + 10:-1]
    # else:
    #     logits = forward(model, input_ids, attention_mask=attention_mask)
    #     logits = logits[:, -(seq_len + 1):-1, config.model.showo.llm_vocab_size + 10:-1]
    # if input_ids存在eoa_token_id,则把第一个eoa后面的token都变成mask_token_id
    eoa_index=None
    eoa_index_tuple=torch.where(input_ids_gen==151845)
    if len(eoa_index_tuple[1])>0:
        # input_ids_gen[:,eoa_index_tuple[1][0]+1:]=mask_token_id
        eoa_index=eoa_index_tuple[1][0]
        # print("-seq_len+eoa_index+1:",-seq_len+eoa_index+1)
        if eoa_index < seq_len - 1:
            input_ids[:,-seq_len+eoa_index+1:]=mask_token_id
        

    use_kv_cache = past_key_values is not None and cached_prefix_input_ids is not None
    if use_kv_cache:
        if kv_attention_mask is None:
            kv_attention_mask = _cached_suffix_attention_mask(model, cached_prefix_input_ids, input_ids)
        logits = forward(
            model,
            input_ids,
            attention_mask=kv_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
    else:
        logits = forward(model, input_ids, attention_mask=attention_mask)
    logits = logits[:, -(seq_len + 1):-1, :]  # [1, 817, 184622]  不需要考虑前面的无噪image
    logits = logits.float()
    # print("logits.shape:", logits.shape)
    # In-place -inf restriction: bit-identical to the former `logits += {0,-inf}` masks
    # but avoids two full-vocab temporaries that OOM the 24 GB cards.
    if allowed_action_token_ids is not None:
        _restrict_logits_to_allowed_ids_(logits[:,-70:,:], allowed_action_token_ids)
    if allowed_image_token_ids is not None:
        _restrict_logits_to_allowed_ids_(logits[:,:-70,:], allowed_image_token_ids)
    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))#(b*seq,vocabsize)
    top_k=None
    if top_k is not None:
        topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)#[B*T, k]
        topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
        sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]#[B*seq_len] 内部下标
        sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])#[B, T]

    else:
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])

    unknown_map = input_ids_gen == mask_token_id  # 找出哪些被mask的？ 
    # print("eoa_index:",eoa_index)
    # if eoa_index is not None:
    #     # print("unknown_map.shape:",unknown_map.shape)
    #     # print("before unknown_map:",unknown_map)
    #     unknown_map[:,eoa_index+1:]=False
    #     # print("after unknown_map:",unknown_map)
    # print("eoa_index:",eoa_index)
    # print("unknown_map:",unknown_map)
    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])#[B, T, 1]
    selected_probs = selected_probs.squeeze(-1)#[B, T]
    selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)

    mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)#(1,1)
    mask_len = torch.max(
        torch.tensor([1], device=logits.device), torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
    )#(B,1) 1<=masklen<=unkonm_map-1
    temperature = temperature * (1.0 - ratio)
    masking = mask_by_random_topk(mask_len, selected_probs, temperature, generator=generator)

    input_ids[:, -seq_len:] = torch.where(masking, mask_token_id,sampled_ids )
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)

    return input_ids, input_ids_gen, temperature, sampled_ids


def denoise_image(
    model, 
    input_ids,
    input_ids_gen, 
    # uncond_input_ids, 
    # uncond_prefix, 
    attention_mask, 
    # config, 
    generator, 
    ratio, 
    mask_token_id, 
    noise_schedule, 
    seq_len=747, 
    temperature=1,
    allowed_action_token_ids=None,
    allowed_image_token_ids=None,
    past_key_values=None,
    cached_prefix_input_ids=None,
    kv_attention_mask=None,
    # eoa_index=None,
    ):
    


    use_kv_cache = past_key_values is not None and cached_prefix_input_ids is not None
    if use_kv_cache:
        if kv_attention_mask is None:
            kv_attention_mask = _cached_suffix_attention_mask(model, cached_prefix_input_ids, input_ids)
        logits = forward(
            model,
            input_ids,
            attention_mask=kv_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
    else:
        # if attention_mask is None:
        #     attention_mask = _full_denoise_attention_mask(model, input_ids)
        # logits = forward(model, input_ids, attention_mask=attention_mask)
        logits = forward(model, input_ids)
    logits = logits[:, -(seq_len + 1):-1, :]
    logits = logits.float()
    # print("logits.shape:", logits.shape)
    # if allowed_action_token_ids is not None:
    #     mask = torch.full_like(logits[:,-1:,:], float('-inf'))
    #     allowed_action_token_ids_tensor = torch.tensor(allowed_action_token_ids, device=logits.device)  # (vocab_size, )
    #     mask[:,:,allowed_action_token_ids_tensor]=0
    #     logits[:,-1:,:] += mask
    if allowed_image_token_ids is not None:
        mask = torch.full_like(logits[:,:,:], float('-inf'))
        allowed_image_token_ids_tensor = torch.tensor(allowed_image_token_ids, device=logits.device)  # (vocab_size, )
        mask[:,:,allowed_image_token_ids_tensor]=0
        logits[:,:,:] += mask
    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))#(b*seq,vocabsize)
    top_k=None
    if top_k is not None:
        topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)#[B*T, k]
        topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
        sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]#[B*seq_len] 内部下标
        sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])#[B, T]

    else:
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])

    unknown_map = input_ids_gen == mask_token_id

    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])#[B, T, 1]
    selected_probs = selected_probs.squeeze(-1)#[B, T]
    selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)

    mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)#(1,1)
    mask_len = torch.max(
        torch.tensor([1], device=logits.device), torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
    )#(B,1) 1<=masklen<=unkonm_map-1
    temperature = temperature * (1.0 - ratio)
    masking = mask_by_random_topk(mask_len, selected_probs, temperature, generator=generator)

    input_ids[:, -seq_len:] = torch.where(masking, mask_token_id,sampled_ids )
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)
    return input_ids, input_ids_gen, temperature, sampled_ids

def denoise_action(
    model, 
    input_ids,
    input_ids_gen, 
    # uncond_input_ids, 
    # uncond_prefix, 
    attention_mask, 
    # config, 
    generator, 
    ratio, 
    mask_token_id, 
    noise_schedule, 
    seq_len=70, 
    temperature=1,
    allowed_action_token_ids=None,
    past_key_values=None,
    cached_prefix_input_ids=None,
    kv_attention_mask=None,
    prefix_next_logits=None,

    # eoa_index=None,
    ):
   
    eoa_index=None
    eoa_index_tuple=torch.where(input_ids_gen==151845)
    if len(eoa_index_tuple[1])>0:
        # input_ids_gen[:,eoa_index_tuple[1][0]+1:]=mask_token_id
        eoa_index=eoa_index_tuple[1][0]
        # print("-seq_len+eoa_index+1:",-seq_len+eoa_index+1)
        if eoa_index < seq_len - 1:
            input_ids[:,-seq_len+eoa_index+1:]=mask_token_id
        

    use_kv_cache = past_key_values is not None and cached_prefix_input_ids is not None
    if use_kv_cache:
        if kv_attention_mask is None:
            kv_attention_mask = _cached_suffix_attention_mask(model, cached_prefix_input_ids, input_ids)
        logits = forward(
            model,
            input_ids,
            attention_mask=kv_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
    else:
        if attention_mask is None:
            attention_mask = _full_denoise_attention_mask(model, input_ids)
        logits = forward(model, input_ids, attention_mask=attention_mask)
    if use_kv_cache and input_ids.shape[1] == seq_len:
        if prefix_next_logits is None:
            prefix_next_logits = torch.zeros_like(logits[:, :1, :])
        else:
            prefix_next_logits = prefix_next_logits.to(device=logits.device, dtype=logits.dtype)
        logits = torch.cat([prefix_next_logits, logits[:, :seq_len - 1, :]], dim=1)
    else:
        logits = logits[:, -(seq_len + 1):-1, :]
    logits = logits.float()
    # print("logits.shape:", logits.shape)
    if allowed_action_token_ids is not None:
        mask = torch.full_like(logits, float('-inf'))
        allowed_action_token_ids_tensor = torch.tensor(allowed_action_token_ids, device=logits.device)  # (vocab_size, )
        mask[:,:,allowed_action_token_ids_tensor]=0
        logits += mask
    
    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))#(b*seq,vocabsize)
    top_k=None
    if top_k is not None:
        topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)#[B*T, k]
        topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
        sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]#[B*seq_len] 内部下标
        sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])#[B, T]

    else:
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])

    unknown_map = input_ids_gen == mask_token_id
    # print("eoa_index:",eoa_index)
    if eoa_index is not None:

        unknown_map[:,eoa_index+1:]=False

    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])#[B, T, 1]
    selected_probs = selected_probs.squeeze(-1)#[B, T]
    selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)

    mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)#(1,1)
    mask_len = torch.max(
        torch.tensor([1], device=logits.device), torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
    )#(B,1) 1<=masklen<=unkonm_map-1
    temperature = temperature * (1.0 - ratio)
    masking = mask_by_random_topk(mask_len, selected_probs, temperature, generator=generator)

    input_ids[:, -seq_len:] = torch.where(masking, mask_token_id,sampled_ids )
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)

    return input_ids, input_ids_gen, temperature, sampled_ids

def forward(
    model,
    input_ids,
    input_embeddings=None,
    attention_mask=None,
    labels=None,
    label_smoothing=0.0,
    config=None,
    labels_mask_text=None,
    labels_mask_image=None,
    past_key_values=None,
    use_cache=None,
    **kwargs,
):
    if attention_mask is not None:
        attention_mask = attention_mask.to(dtype=model.dtype)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=use_cache if use_cache is not None else past_key_values is not None,
    )
    logits = outputs['logits']

    if labels is not None:
        raise NotImplementedError

    return logits


_KV_CACHE_WARNED = set()

def _warn_kv_once(key, message):
    if key in _KV_CACHE_WARNED:
        return
    _KV_CACHE_WARNED.add(key)
    print(message, flush=True)

def _causal_attention_bias(input_ids, dtype):
    batch_size, seq_len = input_ids.shape
    device = input_ids.device
    nonpad_cols = (input_ids != 151643).unsqueeze(1)
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).unsqueeze(0)
    allowed = causal & nonpad_cols
    bias = (~allowed).unsqueeze(1).to(torch.float32)
    return bias.masked_fill_(bias.bool(), float('-inf')).to(dtype=dtype)


def _build_blockwise_attn_mask_v4(
    sequence,
    boi_token_id=151852,
    boa_token_id=151844,
    pad_token_id=151643,
    return_bool_mask=False,
    past_key_values_length=0,
    allow_missing_boa=True,
):
    B, L = sequence.shape
    device = sequence.device
    P = int(past_key_values_length)

    is_pad = sequence == pad_token_id
    nonpad = ~is_pad
    has_valid_tokens = nonpad.any(dim=-1)

    boi_mask = sequence == boi_token_id
    boa_mask = sequence == boa_token_id

    if has_valid_tokens.any():
        if not boi_mask.any(dim=-1)[has_valid_tokens].all():
            raise ValueError("Cannot find BOI token in some valid sequences.")
        if not allow_missing_boa and not boa_mask.any(dim=-1)[has_valid_tokens].all():
            raise ValueError("Cannot find BOA token in some valid sequences.")

    text_end = torch.argmax(boi_mask.to(torch.uint8), dim=-1, keepdim=True)
    first_boa = torch.argmax(boa_mask.to(torch.uint8), dim=-1, keepdim=True)
    valid_len = nonpad.long().sum(dim=-1, keepdim=True)
    has_boa = boa_mask.any(dim=-1, keepdim=True)
    action_start = torch.where(has_boa, first_boa, valid_len)

    image_len = action_start - text_end
    if has_valid_tokens.any():
        valid_image_len = image_len[has_valid_tokens]
        if (valid_image_len <= 0).any():
            raise ValueError(
                f"Invalid image region: action_start ({action_start}) <= text_end ({text_end})"
            )
        if (valid_image_len % 2 != 0).any():
            raise ValueError("Image region length should be even.")

    image_mid = text_end + image_len // 2
    pos = torch.arange(L, device=device).unsqueeze(0)

    is_block1 = (pos >= 0) & (pos < text_end)
    is_block2 = (pos >= text_end) & (pos < image_mid)
    is_block3 = (pos >= image_mid) & (pos < action_start)
    is_block4 = (pos >= action_start) & (pos < L)

    block_id = (
        (is_block1 * 1) + (is_block2 * 2) + (is_block3 * 3) + (is_block4 * 4)
    )
    block_type = (is_block1 * 0) + ((is_block2 | is_block3) * 1) + (is_block4 * 2)
    block_id = torch.where(nonpad, block_id, 0)
    block_type = torch.where(nonpad, block_type, -1)

    query_block = block_id.unsqueeze(-1)
    key_block = block_id.unsqueeze(1)
    query_type = block_type.unsqueeze(-1)
    nonpad_cols = nonpad.unsqueeze(1)

    same_block = (query_block == key_block) & (query_block > 0)
    prev_block = (key_block < query_block) & (key_block > 0)
    tril = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device)).unsqueeze(0)

    same_text_causal = same_block & (query_type == 0) & tril
    same_image_action_bidir = same_block & ((query_type == 1) | (query_type == 2))
    allowed_cur = (same_text_causal | same_image_action_bidir | prev_block) & nonpad_cols
    allowed_cur = torch.where(is_pad.unsqueeze(-1), nonpad_cols, allowed_cur)

    bad_rows = (~allowed_cur.any(dim=-1)) & nonpad
    if bad_rows.any():
        raise RuntimeError(
            f"Non-pad query rows are fully blocked. num_bad={bad_rows.sum().item()}"
        )

    if P > 0:
        allowed_past = torch.ones((B, L, P), dtype=torch.bool, device=device)
        allowed_full = torch.cat([allowed_past, allowed_cur], dim=-1)
    else:
        allowed_full = allowed_cur

    mask4d = allowed_full.unsqueeze(1)
    if return_bool_mask:
        return mask4d
    return (~mask4d).to(torch.float32).masked_fill_((~mask4d), float("-inf"))


def _prefix_cache_attention_mask(model, input_ids):
    base_model = getattr(model, 'model', None)
    dtype = model.dtype
    if base_model is not None and getattr(base_model, 'use_blockwise_attn_mask', False):
        try:
            return emu3_build_blockwise_attn_mask(
                input_ids,
                boi_token_id=151852,
                eoi_token_id=151853,
                pad_token_id=151643,
                boa_token_id=151844,
                eoa_token_id=151845,
                include_boundary_as_image=True,
                return_bool_mask=False,
                past_key_values_length=0,
            ).to(dtype=dtype)
        except Exception as exc:
            _warn_kv_once('prefix_blockwise_to_causal', f'[kv-cache] falling back to causal prefix mask: {exc}')
            return _causal_attention_bias(input_ids, dtype)
    if base_model is not None and getattr(base_model, 'use_bidirectional_attn_mask', False):
        try:
            return attn_mask_image_blocks_bidir_after_second(
                input_ids,
                boi_token_id=151852,
                eoi_token_id=151853,
                pad_token_id=151643,
                boa_token_id=151844,
                eoa_token_id=151845,
                include_boundary_as_image=True,
                return_bool_mask=False,
                past_key_values_length=0,
            ).to(dtype=dtype)
        except Exception as exc:
            _warn_kv_once('prefix_bidir_to_causal', f'[kv-cache] falling back to causal prefix mask: {exc}')
            return _causal_attention_bias(input_ids, dtype)
    return torch.ones_like(input_ids)


def _full_denoise_attention_mask(model, input_ids):
    base_model = getattr(model, 'model', None)
    dtype = model.dtype
    if base_model is not None and getattr(base_model, 'use_blockwise_attn_mask', False):
        try:
            return _build_blockwise_attn_mask_v4(
                input_ids,
                boi_token_id=151852,
                boa_token_id=151844,
                pad_token_id=151643,
                return_bool_mask=False,
                past_key_values_length=0,
                allow_missing_boa=True,
            ).to(dtype=dtype)
        except Exception as exc:
            _warn_kv_once('full_v4_to_legacy', f'[attention-mask] falling back to legacy full mask: {exc}')
            return emu3_build_blockwise_attn_mask(
                input_ids,
                boi_token_id=151852,
                eoi_token_id=151853,
                pad_token_id=151643,
                boa_token_id=151844,
                eoa_token_id=151845,
                include_boundary_as_image=True,
                return_bool_mask=False,
                past_key_values_length=0,
            ).to(dtype=dtype)
    if base_model is not None and getattr(base_model, 'use_bidirectional_attn_mask', False):
        return attn_mask_image_blocks_bidir_after_second(
            input_ids,
            boi_token_id=151852,
            eoi_token_id=151853,
            pad_token_id=151643,
            boa_token_id=151844,
            eoa_token_id=151845,
            include_boundary_as_image=True,
            return_bool_mask=False,
            past_key_values_length=0,
        ).to(dtype=dtype)
    return torch.ones_like(input_ids)


def _cached_suffix_attention_mask(model, cached_prefix_input_ids, cached_input_ids):
    full_input_ids = torch.cat([cached_prefix_input_ids, cached_input_ids], dim=1)
    query_start = cached_prefix_input_ids.shape[1]
    base_model = getattr(model, 'model', None)
    dtype = model.dtype
    if base_model is not None and getattr(base_model, 'use_blockwise_attn_mask', False):
        try:
            # mask = _build_blockwise_attn_mask_v4(
            #     full_input_ids,
            #     boi_token_id=151852,
            #     boa_token_id=151844,
            #     pad_token_id=151643,
            #     return_bool_mask=False,
            #     past_key_values_length=0,
            #     allow_missing_boa=True,
            # )
            mask = build_blockwise_attn_mask_v3(
                full_input_ids,
                boi_token_id=151852,
                eoi_token_id=151853,
                boa_token_id=151844,
                eoa_token_id=151845,
                pad_token_id=151643,
                include_boundary_as_image=True,
                return_bool_mask=False,
                past_key_values_length=0,
            )
        except Exception as exc:
            _warn_kv_once('suffix_v4_to_legacy', f'[kv-cache] falling back to legacy blockwise suffix mask: {exc}')
            mask = emu3_build_blockwise_attn_mask(
                full_input_ids,
                boi_token_id=151852,
                eoi_token_id=151853,
                pad_token_id=151643,
                boa_token_id=151844,
                eoa_token_id=151845,
                include_boundary_as_image=True,
                return_bool_mask=False,
                past_key_values_length=0,
            )
        return mask[:, :, query_start:, :].to(dtype=dtype)
    if base_model is not None and getattr(base_model, 'use_bidirectional_attn_mask', False):
        mask = attn_mask_image_blocks_bidir_after_second(
            full_input_ids,
            boi_token_id=151852,
            eoi_token_id=151853,
            pad_token_id=151643,
            boa_token_id=151844,
            eoa_token_id=151845,
            include_boundary_as_image=True,
            return_bool_mask=False,
            past_key_values_length=0,
        )
        return mask[:, :, query_start:, :].to(dtype=dtype)
    return torch.ones_like(full_input_ids)


@torch.no_grad()
def prepare_denoise_kv_cache(model, prefix_input_ids):
    if prefix_input_ids.shape[1] < 2:
        return None
    cached_prefix_input_ids = prefix_input_ids[:, :-1]
    bridge_input_ids = prefix_input_ids[:, -1:]
    try:
        prefix_attention_mask = _prefix_cache_attention_mask(model, cached_prefix_input_ids)
        outputs = model(
            input_ids=cached_prefix_input_ids,
            attention_mask=prefix_attention_mask,
            use_cache=True,
        )
    except Exception as exc:
        _warn_kv_once('prepare_disabled', f'[kv-cache] disabled for this step: {type(exc).__name__}: {exc}')
        return None
    return {
        'past_key_values': outputs['past_key_values'],
        'cached_prefix_input_ids': cached_prefix_input_ids,
        'bridge_input_ids': bridge_input_ids,
    }

@torch.no_grad()
def prepare_denoise_kv_cache_full(model, prefix_input_ids):
    """Cache the complete conditioning prefix for phase-2 dLLM caching.

    The observation tokens form a bidirectional attention block. Holding the
    final prefix token out as a bridge changes the cached representation of
    that block and also leaves an 818-row decoder suffix, while the dLLM
    feature cache is defined over the 817 generated rows. The first generated
    token is predicted by the final prefix logit stored here.
    """
    if prefix_input_ids.shape[1] < 1:
        return None
    try:
        prefix_attention_mask = _prefix_cache_attention_mask(model, prefix_input_ids)
        outputs = model(
            input_ids=prefix_input_ids,
            attention_mask=prefix_attention_mask,
            use_cache=True,
        )
    except Exception as exc:
        _warn_kv_once(
            'prepare_full_disabled',
            f'[kv-cache] full-prefix cache disabled for this step: {type(exc).__name__}: {exc}',
        )
        return None
    return {
        'past_key_values': outputs['past_key_values'],
        'cached_prefix_input_ids': prefix_input_ids,
        'prefix_next_logits': outputs['logits'][:, -1:, :].detach().clone(),
    }


def _prepend_prefix_logit_(logits, prefix_logit, out_len, chunk=64):
    """In-place, bounded-memory equivalent of
    ``torch.cat([prefix_logit, logits[:, :out_len - 1, :]], dim=1)``.

    The per-step logits tensor is large (``[N, ~817, vocab]`` float32 ~= 576
    MiB per particle) and ``torch.cat`` allocates a second full-size copy.
    This shifts the existing tensor down by one row (dropping the last row)
    and writes ``prefix_logit`` into row 0 using at most ``chunk`` rows of
    scratch memory. Result is bit-identical to the cat.
    """
    prefix_logit = prefix_logit.to(device=logits.device, dtype=logits.dtype)
    j = out_len
    while j > 1:
        lo = max(1, j - chunk)
        logits[:, lo:j, :] = logits[:, lo - 1:j - 1, :].clone()
        j = lo
    logits[:, :1, :] = prefix_logit
    return logits[:, :out_len, :]


def _expand_kv_cache_batch(kv_cache, num_particles):
    """Broadcast a batch-1 denoise KV cache to N particle rows.

    The prefix keys/values are read-only during suffix denoising (the model
    concatenates fresh suffix KV onto copies each forward), so batch-dim
    ``expand`` views share the underlying storage across particles.
    """
    if kv_cache is None or num_particles <= 1:
        return kv_cache
    expanded = dict(kv_cache)
    past = kv_cache['past_key_values']
    if hasattr(past, 'to_legacy_cache'):
        past = past.to_legacy_cache()
    new_past = []
    for layer in past:
        key, value = layer[0], layer[1]
        rest = tuple(layer[2:]) if len(layer) > 2 else ()
        new_past.append(
            (
                key.expand(num_particles, *key.shape[1:]),
                value.expand(num_particles, *value.shape[1:]),
            )
            + rest
        )
    expanded['past_key_values'] = tuple(new_past)
    for name in ('cached_prefix_input_ids', 'bridge_input_ids', 'prefix_next_logits'):
        tensor = expanded.get(name)
        if tensor is not None:
            expanded[name] = tensor.expand(num_particles, *tensor.shape[1:])
    return expanded


def _trim_past_key_values(past_key_values, trim_tokens):
    if trim_tokens <= 0:
        return past_key_values
    if hasattr(past_key_values, 'delete_false_key_value'):
        past_key_values.delete_false_key_value(trim_tokens)
        return past_key_values
    trimmed = []
    for layer in past_key_values:
        key, value = layer[:2]
        new_layer = (key[..., :-trim_tokens, :], value[..., :-trim_tokens, :])
        if len(layer) > 2:
            new_layer = new_layer + tuple(layer[2:])
        trimmed.append(new_layer)
    return tuple(trimmed)


def _action_image_cache_attention_mask(model, cached_prefix_input_ids, image_suffix_input_ids, action_input_ids):
    full_for_mask = torch.cat([cached_prefix_input_ids, image_suffix_input_ids, action_input_ids], dim=1)
    query_start = cached_prefix_input_ids.shape[1]
    query_end = query_start + image_suffix_input_ids.shape[1]
    base_model = getattr(model, 'model', None)
    dtype = model.dtype
    if base_model is not None and getattr(base_model, 'use_blockwise_attn_mask', False):
        try:
            mask = _build_blockwise_attn_mask_v4(
                full_for_mask,
                boi_token_id=151852,
                boa_token_id=151844,
                pad_token_id=151643,
                return_bool_mask=False,
                past_key_values_length=0,
                allow_missing_boa=True,
            )
        except Exception as exc:
            _warn_kv_once('action_image_v4_to_legacy', f'[kv-cache] falling back to legacy action image cache mask: {exc}')
            mask = emu3_build_blockwise_attn_mask(
                full_for_mask,
                boi_token_id=151852,
                eoi_token_id=151853,
                pad_token_id=151643,
                boa_token_id=151844,
                eoa_token_id=151845,
                include_boundary_as_image=True,
                return_bool_mask=False,
                past_key_values_length=0,
            )
        return mask[:, :, query_start:query_end, :query_end].to(dtype=dtype)
    if base_model is not None and getattr(base_model, 'use_bidirectional_attn_mask', False):
        mask = attn_mask_image_blocks_bidir_after_second(
            full_for_mask,
            boi_token_id=151852,
            eoi_token_id=151853,
            pad_token_id=151643,
            boa_token_id=151844,
            eoa_token_id=151845,
            include_boundary_as_image=True,
            return_bool_mask=False,
            past_key_values_length=0,
        )
        return mask[:, :, query_start:query_end, :query_end].to(dtype=dtype)
    return torch.ones(
        (image_suffix_input_ids.shape[0], 1, image_suffix_input_ids.shape[1], query_end),
        device=image_suffix_input_ids.device,
        dtype=dtype,
    )


def prepare_action_denoise_kv_cache(model, base_kv_cache, image_suffix_input_ids, action_input_ids):
    if base_kv_cache is None or image_suffix_input_ids.shape[1] < 1:
        return None
    action_len = action_input_ids.shape[1]
    combined_input_ids = torch.cat([image_suffix_input_ids, action_input_ids], dim=1)
    try:
        attention_mask = _cached_suffix_attention_mask(
            model,
            base_kv_cache['cached_prefix_input_ids'],
            combined_input_ids,
        )
        outputs = model(
            input_ids=combined_input_ids,
            attention_mask=attention_mask,
            past_key_values=base_kv_cache['past_key_values'],
            use_cache=True,
        )
    except Exception as exc:
        _warn_kv_once('action_prepare_disabled', f'[kv-cache] action cache disabled for this step: {type(exc).__name__}: {exc}')
        return None
    return {
        'past_key_values': _trim_past_key_values(outputs['past_key_values'], action_len),
        'cached_prefix_input_ids': torch.cat(
            [base_kv_cache['cached_prefix_input_ids'], image_suffix_input_ids],
            dim=1,
        ),
        'prefix_next_logits': outputs['logits'][:, image_suffix_input_ids.shape[1] - 1:image_suffix_input_ids.shape[1], :].detach(),
    }

def log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))

def gumbel_noise(t, generator=None):
    noise = torch.zeros_like(t).uniform_(0, 1, generator=generator)
    return -log(-log(noise))
def make_mask_image(input_ids, mask_token_id,mask_begin=151852,mask_end=151853):
    is_boi =(input_ids == mask_begin)
    is_eoi=(input_ids == mask_end)
    starts_cum = torch.cumsum(is_boi, dim=1)
    ends_cum   = torch.cumsum(is_eoi, dim=1)
    is_mask=(starts_cum-ends_cum>0) & (~is_boi) & (~is_eoi)
    mask_inputs=torch.full_like(input_ids,mask_token_id)
    mask_inputs=torch.where(is_mask,mask_inputs,input_ids)
    mask_inputs=mask_inputs[:,:-1]
    return mask_inputs
def make_mask_action(mask_token_id,new_action_len=70):
    mask_action=torch.full((1, new_action_len),mask_token_id)
    mask_action[:,0]=151844
    return mask_action

def make_mask(input_ids, mask_token_id,mask_begin=151852,mask_end=151853,new_action_len=70):
    is_boi =(input_ids == mask_begin)
    # print("is_boi:",~is_boi)
    is_eoi=(input_ids == mask_end)
    # is_boa=(input_ids == 151844)
    starts_cum = torch.cumsum(is_boi, dim=1)
    ends_cum   = torch.cumsum(is_eoi, dim=1)
    is_mask=(starts_cum-ends_cum>0) & (~is_boi) & (~is_eoi) 
    # print("is_mask:",is_mask)
    mask_inputs=torch.full_like(input_ids,mask_token_id)
    mask_inputs=torch.where(is_mask,mask_inputs,input_ids)
    mask_action=torch.full((1, new_action_len-1),mask_token_id)
    mask_inputs=torch.cat([mask_inputs,mask_action],dim=1)
    # print("mask_inputs:",mask_inputs)
    return mask_inputs
    # mask_inputs[is_mask]=input_ids[is_mask]
    # prefix=[151852, 16, 9, 17, 20, 9, 17, 20, 151851]
    # postfix=[]


def build_blockwise_attn_mask(
    sequence: torch.Tensor,                     # [B, L]
    boi_token_id: int = 151852,
    eoi_token_id: int = 151853,
    boa_token_id: int = 151844,
    eoa_token_id: int = 151845,
    pad_token_id: int = 151643,
    include_boundary_as_image: bool = True,     # True: <BOI>/<EOI> 也算图像块
    return_bool_mask: bool = True,              # False: 返回加性 bias(允许=0/屏蔽=-inf)
    past_key_values_length: int = 0,            # <-- KV cache 长度（列前缀）
):
    B, L = sequence.shape
    device = sequence.device
    P = int(past_key_values_length)             # 过去的 key 列数
    K = P + L                                   # 总 key 列

    # 标注
    is_pad = (sequence == pad_token_id)
    is_boi = (sequence == boi_token_id) | (sequence == boa_token_id)
    is_eoi = (sequence == eoi_token_id) | (sequence == eoa_token_id)

    # 图像/动作块定位
    starts_cum = torch.cumsum(is_boi, dim=1)
    ends_cum   = torch.cumsum(is_eoi, dim=1)
    level = (starts_cum - ends_cum).clamp(min=0)
    is_image = (level > 0) | is_boi | is_eoi if include_boundary_as_image else (level > 0)
    is_text = ~is_image

    # 切块 + 块序号
    cur = is_image
    prev = torch.zeros_like(cur); prev[:, 1:] = cur[:, :-1]
    block_start = (cur != prev) | torch.zeros((B,1), dtype=torch.bool, device=device)
    block_id = torch.cumsum(block_start.to(torch.int32), dim=1)  # [B,L] 1-based

    # 块间因果（当前段内）
    query_block = block_id[:, :, None]   # [B,L,1]
    key_block   = block_id[:, None, :]   # [B,1,L]
    allowed_cur = (key_block <= query_block)      # [B,L,L]

    # 文本块内因果（当前段内）
    tril = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device))
    allowed_cur &= ((~is_text)[:, :, None] | tril[None, :, :])

    # 屏蔽当前段内的 PAD 列（列维度）
    allowed_cur &= ~is_pad[:, None, :]   # [B,L,L]

    # ===== 关键：拼接过去的列（KV cache）到左侧，得到 [B,L,K] =====
    if P > 0:
        # 过去列：对所有 query 允许（它们都属于“之前的块”）；如需更严格规则，可在这里加限制
        allowed_past = torch.ones((B, L, P), dtype=torch.bool, device=device)
        allowed_full = torch.cat([allowed_past, allowed_cur], dim=-1)  # [B,L,P+L]
    else:
        allowed_full = allowed_cur  # [B,L,L]

    # 如果你还想禁止“PAD 行”作为查询（较少见），可再： allowed_full[is_pad] = False

    mask4d = allowed_full.unsqueeze(1)  # [B,1,L,K]
    if return_bool_mask:
        return mask4d
    else:
        bias = (~mask4d).to(torch.float32)
        bias = bias.masked_fill(bias.bool(), float("-inf"))
        return bias


# def denoise(
#     model, 
#     input_ids,
#     input_ids_gen, 
#     # uncond_input_ids, 
#     # uncond_prefix, 
#     attention_mask, 
#     # config, 
#     generator, 
#     ratio, 
#     mask_token_id, 
#     noise_schedule, 
#     seq_len=747+70, 
#     temperature=1,
#     allowed_action_token_ids=None,
#     allowed_image_token_ids=None,
#     # eoa_index=None,
#     ):
#     # if uncond_input_ids is not None and config.training.guidance_scale > 0:
#     #     uncond_input_ids = torch.cat(
#     #         [uncond_prefix, input_ids[:, config.dataset.preprocessing.max_seq_length + 1:]], dim=1)
#     #     model_input = torch.cat([input_ids, uncond_input_ids])
#     #     cond_logits, uncond_logits = forward(model, model_input, attention_mask=attention_mask).chunk(2)
#     #     logits = (1 + config.training.guidance_scale) * cond_logits - config.training.guidance_scale * uncond_logits
#     #     logits = logits[:, -(seq_len + 1):-1, config.model.showo.llm_vocab_size + 10:-1]
#     # else:
#     #     logits = forward(model, input_ids, attention_mask=attention_mask)
#     #     logits = logits[:, -(seq_len + 1):-1, config.model.showo.llm_vocab_size + 10:-1]
#     # if input_ids存在eoa_token_id,则把第一个eoa后面的token都变成mask_token_id
#     eoa_index=None
#     eoa_index_tuple=torch.where(input_ids==151845)
#     if len(eoa_index_tuple[1])>0:
#         # input_ids_gen[:,eoa_index_tuple[1][0]+1:]=mask_token_id
#         eoa_index=eoa_index_tuple[1][0]
#         # print("-seq_len+eoa_index+1:",-seq_len+eoa_index+1)
#         input_ids[:,eoa_index+1:]=mask_token_id
        

#     logits = forward(model, input_ids, attention_mask=attention_mask)
#     logits = logits[:, -(seq_len + 1):-1, :]
#     # print("logits.shape:", logits.shape)
#     if allowed_action_token_ids is not None:
#         mask = torch.full_like(logits[:,-71:,:], float('-inf'))
#         allowed_action_token_ids_tensor = torch.tensor(allowed_action_token_ids, device=logits.device)  # (vocab_size, )
#         mask[:,:,allowed_action_token_ids_tensor]=0
#         logits[:,-71:,:] += mask
#     if allowed_image_token_ids is not None:
#         mask = torch.full_like(logits[:,:-71,:], float('-inf'))
#         allowed_image_token_ids_tensor = torch.tensor(allowed_image_token_ids, device=logits.device)  # (vocab_size, )
#         mask[:,:,allowed_image_token_ids_tensor]=0
#         logits[:,:-71,:] += mask
#     probs = logits.softmax(dim=-1)
#     sampled = probs.reshape(-1, logits.size(-1))#(b*seq,vocabsize)
#     top_k=None
#     if top_k is not None:
#         topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)#[B*T, k]
#         topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
#         sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]#[B*seq_len] 内部下标
#         sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])#[B, T]

#     else:
#         sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])

#     unknown_map = input_ids_gen == mask_token_id
    
#     # print("eoa_index:",eoa_index)
#     if eoa_index is not None:
#         # print("unknown_map.shape:",unknown_map.shape)
#         # print("before unknown_map:",unknown_map)
#         len_prompt=input_ids.shape[1]-seq_len
#         unknown_map[:,eoa_index-len_prompt+1:]=False
#         # unknown_map[:,eoa_index+1:]=False
#         # print("after unknown_map:",unknown_map)
#     # print("eoa_index:",eoa_index)
#     # print("unknown_map:",unknown_map)
#     sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

#     mask_ratio = noise_schedule(torch.tensor(ratio))
#     selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])#[B, T, 1]
#     selected_probs = selected_probs.squeeze(-1)#[B, T]
#     selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)

#     mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)#(1,1)
#     mask_len = torch.max(
#         torch.tensor([1], device=logits.device), torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
#     )#(B,1) 1<=masklen<=unkonm_map-1
#     temperature = temperature * (1.0 - ratio)
#     masking = mask_by_random_topk(mask_len, selected_probs, temperature, generator=generator)

#     input_ids[:, -seq_len:] = torch.where(masking, mask_token_id,sampled_ids )
#     input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)

#     return input_ids, input_ids_gen, temperature, sampled_ids


class EmuVLAModel_i_ia_dis_2stage(EmuVLAModel):
    def __init__(self,emu_hub,vq_hub,vision_hub,device,raw_calvin=True,use_jacobi_generate=False,window_size=1,use_mutil_maxnewtokens=False,**kwargs):
        super().__init__(
            emu_hub,
            vq_hub,
            vision_hub,
            device,
            raw_calvin,
            use_jacobi_generate,
            action_tokenizer_path=kwargs.get("action_tokenizer"),
        )
        self.window_size=window_size
        
        torch.set_printoptions(threshold=2000)
        self.vision_queue = Queue(maxsize=self.window_size)  
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)
        self.use_mutil_maxnewtokens=use_mutil_maxnewtokens
        self.max_new_tokens=kwargs.get("max_new_tokens",747+70)
        self.predict_action_frames=kwargs.get("action_chunk",10)
        self.action_steps=kwargs.get("action_steps",28)
        self.image_steps=kwargs.get("image_steps",64)
        self.steps=kwargs.get("steps",72)
        self.use_kv_cache=kwargs.get("use_kv_cache",True)
        self.kv_cache_hits=0
        self.kv_cache_misses=0
        self.kv_cache_prefix_tokens=0
        self.kv_cache_suffix_tokens=0
        self.action_kv_cache_hits=0
        self.action_kv_cache_misses=0
        self.action_kv_cache_prefix_tokens=0
        self.action_kv_cache_suffix_tokens=0
        print("use EmuVLAModel_i_ia_dis_2stage")
        print("self.window_size:",self.window_size)
        print("self.predict_action_frames:",self.predict_action_frames)
        print("self.max_new_tokens:",self.max_new_tokens)
        print("self.use_mutil_maxnewtokens:",self.use_mutil_maxnewtokens)
        print("self.use_jacobi_generate:",self.use_jacobi_generate)
        print("self.action_steps:",self.action_steps)
        print("self.image_steps:",self.image_steps)
        print("use_kv_cache:",self.use_kv_cache)
        # print("self.steps:",self.steps)


    def step(self, obs, goal):
        """Step function."""
        # preprocess observation
        image_code, gripper_code = self.preprocess(obs, goal, self.action_space)

        # input_dict = dict()
        prompt,neg_prompt = goal, ""

        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None

        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')

        if self.video_mode:
            kwargs = dict(
                    mode='VLA_Video',
                    padding="longest",
                )
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **kwargs)
        else:
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **self.kwargs)
            neg_inputs = self.processor.video_process(text=neg_prompt, video_tokens=video_code, gripper_tokens=gripper_code, context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt",**self.kwargs)
        
        if self.video_mode:
            self.add_image(pos_inputs)
            
            # 获取历史图像和动作
            history = self.get_history()
            action_history = self.get_action_history()

            # 初始化输入ID、token类型ID和attention mask
            all_input_ids = []
            all_token_type_ids = []
            all_attention_mask = []

            # Add text
            all_input_ids.append(text_tokens['input_ids'])
            all_token_type_ids.append(text_tokens['token_type_ids'])
            all_attention_mask.append(text_tokens['attention_mask'])

            # 遍历历史图像
            for i in range(len(history)):
                # print("len(history):",len(history))
                img_input_ids = history[i]['input_ids']#自带boa
                # print("img_input_ids.shape:", img_input_ids.shape)
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                if i==0 :#i2ia 第一个i不需要添加boa_token在最后
                    img_input_ids=img_input_ids[:,:-1]
                    img_token_type_ids=img_token_type_ids[:,:-1]
                    img_attention_mask=img_attention_mask[:,:-1]

                
                # 对应的动作
                if i>0 and i < len(action_history)+1 and self.vision_queue.maxsize > 1:
                    print("len(action_history):",len(action_history))
                    # print("action_history[i-1]:",action_history[i-1])
                    act_input_ids = action_history[i-1]
                    
                    # 动作的token_type_ids和attention_mask分别填充为全0和全1
                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)
                    
                    # 交替添加图像和动作数据
                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    # 若没有对应的动作，添加图像数据
                    all_input_ids.append(img_input_ids)
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)
            # all_input_ids.append(img_input_ids)
            # all_token_type_ids.append(img_token_type_ids)
            # all_attention_mask.append(img_attention_mask)
            # 拼接所有的input_ids、token_type_ids和attention_mask
            concatenated_input_ids = torch.cat(all_input_ids, dim=1)
            concatenated_token_type_ids = torch.cat(all_token_type_ids, dim=1)
            concatenated_attention_mask = torch.cat(all_attention_mask, dim=1)
            
            # 更新pos_inputs
            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = concatenated_input_ids
            # print("final_inputs['input_ids']:", final_inputs['input_ids'])
            final_inputs['token_type_ids'] = concatenated_token_type_ids
            final_inputs['attention_mask'] = concatenated_attention_mask
        else:
            final_inputs = pos_inputs

        if self.use_fast: 
            last_token_id = self.tokenizer.pad_token_id - 1#150618->151642
            # allowed_token_ids = list(range(last_token_id - self.action_tokenizer.vocab_size, last_token_id + 1)) + [self.eoa_token_id]
            allowed_action_token_ids=list(range(last_token_id - self.action_tokenizer.vocab_size + 1, last_token_id + 1)) + [self.eoa_token_id]
            # allowed_image_token_ids = list(range(self.tokenizer.pad_token_id+1 , self.tokenizer.pad_token_id+1 + 32768))+\
            # [self.boi_token_id,self.eoi_token_id,self.img_token_id,self.eof_token_id]+\
            # [16, 9, 15,17, 20]
            allowed_image_token_ids = list(range(151854 , 184622))+\
            [self.img_token_id,self.eof_token_id]+\
            [16, 9, 15,17, 20]

            # action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            mask_schedule = get_mask_chedule("cosine")
            temperature=1
            
            uncond_input_ids = None
            mask_token_id=151848
            top_k=None
            
            # print("input_ids.shape:",final_inputs['input_ids'].shape)
            # print("input_ids_gen.shape:",input_ids_gen.shape)
            prefix_input_ids=final_inputs['input_ids'].to(self.device)
            

            generator = torch.Generator(device=self.device).manual_seed(42)

            
            with torch.no_grad():
            
                    # print("not use vllm")
                    # print("final_inputs.input_ids:", final_inputs.input_ids)
                    # print("final_inputs.attention_mask:", final_inputs.attention_mask)
                    #记录时间 
                kv_cache = prepare_denoise_kv_cache(self.model, prefix_input_ids) if self.use_kv_cache else None
                if kv_cache is not None:
                    self.kv_cache_hits += 1
                    self.kv_cache_prefix_tokens += kv_cache['cached_prefix_input_ids'].shape[1]
                elif self.use_kv_cache:
                    self.kv_cache_misses += 1
                start = time.perf_counter()
                iamge_steps=self.image_steps
                seq_len=747
                eoa_index=None
                input_ids_gen = make_mask_image(history[0]['input_ids'], mask_token_id,mask_begin=151852,mask_end=151853).to(self.device)
                # print("input_ids_gen,shape:",input_ids_gen.shape)
                if kv_cache is not None:
                    input_ids=torch.cat([kv_cache['bridge_input_ids'],input_ids_gen],dim=1).to(self.device)
                    kv_attention_mask = _cached_suffix_attention_mask(self.model, kv_cache['cached_prefix_input_ids'], input_ids)
                else:
                    input_ids=torch.cat([prefix_input_ids,input_ids_gen],dim=1).to(self.device)
                    kv_attention_mask = None
                for step in range(iamge_steps):
                    ratio = 1.0 * (step + 1) / iamge_steps
                    noise_schedule = mask_schedule
                    input_ids, input_ids_gen, temperature, sampled_ids = denoise_image(
                        self.model, 
                        input_ids, 
                        input_ids_gen,
                        # uncond_input_ids,
                        # uncond_prefix, 
                        None, 
                        # config,
                        generator, 
                        ratio, 
                        mask_token_id, 
                        noise_schedule, 
                        seq_len,
                        temperature,
                        allowed_action_token_ids,
                        allowed_image_token_ids,
                        past_key_values=kv_cache['past_key_values'] if kv_cache is not None else None,
                        cached_prefix_input_ids=kv_cache['cached_prefix_input_ids'] if kv_cache is not None else None,
                        kv_attention_mask=kv_attention_mask,
                        )
                # print("output_iamge_ids:",sampled_ids)
                input_ids[:,-seq_len:] = sampled_ids#
                image_suffix_input_ids = input_ids
                input_ids_gen=make_mask_action(mask_token_id,new_action_len=70).to(self.device)
                action_kv_cache = prepare_action_denoise_kv_cache(
                    self.model,
                    kv_cache,
                    image_suffix_input_ids,
                    input_ids_gen,
                ) if kv_cache is not None else None
                if action_kv_cache is not None:
                    self.action_kv_cache_hits += 1
                    self.action_kv_cache_prefix_tokens += action_kv_cache['cached_prefix_input_ids'].shape[1]
                    active_action_kv_cache = action_kv_cache
                else:
                    active_action_kv_cache = kv_cache
                    if kv_cache is not None:
                        self.action_kv_cache_misses += 1

                # print("input_ids_gen.shape:",input_ids_gen.shape)
                if action_kv_cache is not None:
                    input_ids=input_ids_gen.clone().to(self.device)
                    kv_attention_mask = _cached_suffix_attention_mask(self.model, action_kv_cache['cached_prefix_input_ids'], input_ids)
                    self.action_kv_cache_suffix_tokens += input_ids.shape[1]
                else:
                    input_ids=torch.cat([image_suffix_input_ids,input_ids_gen],dim=1).to(self.device)
                    if kv_cache is not None:
                        kv_attention_mask = _cached_suffix_attention_mask(self.model, kv_cache['cached_prefix_input_ids'], input_ids)
                        self.kv_cache_suffix_tokens += input_ids.shape[1]
                action_steps=self.action_steps
                seq_len=70
                for step in range(action_steps):
                    ratio = 1.0 * (step + 1) / action_steps
                    noise_schedule = mask_schedule
                    input_ids, input_ids_gen, temperature, sampled_ids = denoise_action(
                        self.model, 
                        input_ids, 
                        input_ids_gen,
                        # uncond_input_ids,
                        # uncond_prefix, 
                        None, 
                        # config,
                        generator, 
                        ratio, 
                        mask_token_id, 
                        noise_schedule, 
                        seq_len,
                        temperature,
                        allowed_action_token_ids,
                        past_key_values=active_action_kv_cache['past_key_values'] if active_action_kv_cache is not None else None,
                        cached_prefix_input_ids=active_action_kv_cache['cached_prefix_input_ids'] if active_action_kv_cache is not None else None,
                        kv_attention_mask=kv_attention_mask,
                        prefix_next_logits=active_action_kv_cache.get('prefix_next_logits') if active_action_kv_cache is not None else None,
                        )
                # print("sampled_ids.shape:",sampled_ids.shape)
                outputs=sampled_ids
                # print("outputs:",outputs)
                end = time.perf_counter()
                elapsed = end - start
                # print("converge_step:", outputs["converge_step"])

                # outputs = outputs["output_token_ids"]#
                    # print("outputs.shape:", outputs.shape)
                speed = (outputs.shape[-1])/elapsed
                # print("speed:", speed)#token/s
                self.inference_time.append(speed)
  
            # omit the eoa token
           
        
            eoa_token_index=torch.where(outputs==self.eoa_token_id)[1]
            if len(eoa_token_index) > 0:
                orig_outputs = outputs[:, :eoa_token_index[0]+1].clone()
                outputs = outputs[:, :eoa_token_index[0]+1]
                # print("outputs:",outputs)
            else:
                print("find no eoa")
                orig_outputs = outputs.clone()
                outputs = outputs
  
            boa_index=torch.where(outputs==torch.tensor(self.boa_token_id,dtype=outputs.dtype))#"boa_token_id": 151844,
            eoa_index=torch.where(outputs==torch.tensor(self.eoa_token_id,dtype=outputs.dtype))#"eoa_token_id": 151845,
            # print("boa_index:", boa_index)
            # print("eoa_index:", eoa_index)
            # print("outputs:", outputs)
            # print("outputs.shape:", outputs.shape)
            if len(eoa_index[1])>0:
                # print("boa_index:",boa_index)
                outputs=outputs[:,boa_index[1][0]+1:eoa_index[1][0]]
                orig_outputs=orig_outputs[:,boa_index[1][0]+1:eoa_index[1][0]+1]#保留 eoa 去掉boa，因为图像token结束自带一个boa
            else:
                print("find no eoa")
                outputs=outputs[:,boa_index[1][0]+1:]
                # orig_outputs=orig_outputs[:,boa_index[1][0]+1:]#保留 eoa
                # 创建一个（1，10，7）的numpy，值为0
                # action_tensor = np.zeros((1,10,7),dtype=np.float32)
                # action_token_ids = self.action_tokenizer(action_tensor)
                orig_outputs = torch.cat([outputs, torch.tensor(self.eoa_token_id,dtype=outputs.dtype,device=outputs.device).view(1,1)], dim=1)
            
            if outputs.shape[-1] > 70:
                print("outputs:", outputs)
            # print("outputs:", outputs)
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )#[1,10,7]
            action = torch.from_numpy(action_outputs[0])
            # if torch.all(action == 0): 
            #     action_tensor = np.zeros((1,10,7),dtype=np.float32)
            #     action_token_ids = self.action_tokenizer(action_tensor)
            #     orig_outputs = torch.cat(
            #         [torch.as_tensor(action_token_ids,dtype=orig_outputs.dtype),
            #           torch.tensor(self.eoa_token_id,dtype=orig_outputs.dtype).view(1,1)], 
            #           dim=1)

            # print("action:", action)
            if self.video_mode:
                self.add_action(orig_outputs.detach().cpu())

    

        self.rollout_step_counter += 1

        if self.normalize_action:
            action = self.unnormalize_action(action)

        if action.ndim >= 2:
            action[..., -1] = torch.where(action[..., -1] > 0, 1, -1)
        else:
            action[-1] = 1 if action[-1] > 0 else -1

        if self.use_one_step:
            # only one step
            action_pred = np.array(action[0].to(torch.float32))
        else:
            # action chunk
            action_pred = np.array(action.to(torch.float32))
        # print(f"step {self.rollout_step_counter} action {action_pred}")
        return action_pred
    
    
def mask_by_random_topk(
    mask_len,
    probs,
    temperature=1.0,
    generator=None,
    force_lowest_mask=None,
    transition_stats=None,
    confidence_bias=None,
):
    return _mask_by_random_topk_impl(
        mask_len,
        probs,
        temperature=temperature,
        generator=generator,
        force_lowest_mask=force_lowest_mask,
        transition_stats=transition_stats,
        confidence_bias=confidence_bias,
    )


def _loop_remask_select(
    current_ids,
    held_probs,
    *,
    criterion,
    k,
    mask_token_id,
    drop_ref=None,
    drop_delta=1.5,
    best_logprob=None,
    challenger_margin=1.0,
    commit_age=None,
    min_age=0,
    aux_lowconf_k=0,
):
    """Loop-remask positions for one phase-2 step under the configured criterion.

    ``held_probs`` is the model's current probability of the token each
    action slot holds.  Ledger-based criteria (drop needs ``drop_ref``, the
    age gates need ``commit_age``) select nothing until their ledger exists,
    i.e. on the first phase-2 step.  ``aux_lowconf_k`` adds an age-gated
    lowest-confidence budget on top of any primary criterion.
    """
    held_logprob = torch.log(held_probs.float().clamp_min(1e-20))
    if criterion == 'drop':
        if drop_ref is None:
            remask = torch.zeros_like(current_ids, dtype=torch.bool)
        else:
            remask = drop_remask_positions(
                current_ids,
                held_logprob,
                drop_ref,
                mask_token_id=mask_token_id,
                eoa_token_id=151845,
                k=k,
                delta=drop_delta,
            )
    elif criterion == 'challenger':
        if best_logprob is None or (min_age > 0 and commit_age is None):
            remask = torch.zeros_like(current_ids, dtype=torch.bool)
        else:
            remask = challenger_remask_positions(
                current_ids,
                held_logprob,
                best_logprob,
                mask_token_id=mask_token_id,
                eoa_token_id=151845,
                k=k,
                margin=challenger_margin,
                commit_age=commit_age,
                min_age=min_age,
            )
    else:
        remask = loop_remask_positions(
            current_ids,
            held_probs,
            mask_token_id=mask_token_id,
            eoa_token_id=151845,
            k=k,
        )
    if aux_lowconf_k > 0 and commit_age is not None:
        remask = remask | aged_lowconf_remask_positions(
            current_ids,
            held_probs,
            commit_age,
            mask_token_id=mask_token_id,
            eoa_token_id=151845,
            k=aux_lowconf_k,
            min_age=min_age,
            exclude=remask,
        )
    return remask


def _restrict_logits_to_allowed_ids_(logits, allowed_token_ids):
    allowed_token_ids = torch.as_tensor(
        allowed_token_ids,
        dtype=torch.long,
        device=logits.device,
    )
    allowed_logits = logits.index_select(2, allowed_token_ids).clone()
    logits.fill_(-float("inf"))
    logits.index_copy_(2, allowed_token_ids, allowed_logits)
    return logits


class DllmFeatureCache:
    """Per-layer dLLM feature cache for CALVIN two-phase denoising."""

    def __init__(self, model, prefix_past_key_values, prefix_len, gen_len):
        base = model.model
        if hasattr(prefix_past_key_values, "to_legacy_cache"):
            prefix_past_key_values = prefix_past_key_values.to_legacy_cache()
        self.layers = base.layers
        self.num_layers = len(base.layers)
        self.prefix_kv = prefix_past_key_values
        self.prefix_len = int(prefix_len)
        self.gen_len = int(gen_len)
        self.k = [None] * self.num_layers
        self.v = [None] * self.num_layers
        self.attn = [None] * self.num_layers
        self.mlp = [None] * self.num_layers
        self._raw_k = [None] * self.num_layers
        self.ready = False

    def capture_refresh(self, run_forward):
        """Run one normal joint denoise step while capturing decoder features."""
        self.ready = False

        def save(store, idx):
            def hook(module, inputs, output):
                store[idx] = output[0] if isinstance(output, tuple) else output

            return hook

        handles = []
        for idx, layer in enumerate(self.layers):
            handles.append(
                layer.self_attn.k_proj.register_forward_hook(save(self._raw_k, idx))
            )
            handles.append(
                layer.self_attn.v_proj.register_forward_hook(save(self.v, idx))
            )
            handles.append(
                layer.self_attn.register_forward_hook(save(self.attn, idx))
            )
            handles.append(layer.mlp.register_forward_hook(save(self.mlp, idx)))
        try:
            result = run_forward()
        finally:
            for handle in handles:
                handle.remove()
        self._finalize()
        return result

    def _finalize(self):
        """Convert captured suffix K projections to absolute-position RoPE K."""
        attn0 = self.layers[0].self_attn
        n_kv = attn0.num_key_value_heads
        head_dim = attn0.head_dim
        total_len = self.prefix_len + self.gen_len
        pos_ids = None
        for idx, layer in enumerate(self.layers):
            raw = self._raw_k[idx]
            if raw is None or raw.shape[1] != self.gen_len:
                actual = None if raw is None else raw.shape[1]
                raise RuntimeError(
                    "dLLM refresh captured an unexpected suffix length: "
                    f"expected {self.gen_len}, got {actual}"
                )
            bsz = raw.shape[0]
            key_states = raw.view(
                bsz,
                self.gen_len,
                n_kv,
                head_dim,
            ).transpose(1, 2)
            cos, sin = layer.self_attn.rotary_emb(key_states, seq_len=total_len)
            if pos_ids is None:
                pos_ids = torch.arange(
                    self.prefix_len,
                    total_len,
                    device=raw.device,
                ).unsqueeze(0)
            key_states, _ = apply_rotary_pos_emb(
                key_states,
                key_states,
                cos,
                sin,
                pos_ids,
            )
            self.k[idx] = key_states.contiguous()
            self._raw_k[idx] = None
        self.ready = True


def denoise_2phase_dllm_cached(
    model,
    input_ids,
    input_ids_gen,
    feature_cache,
    generator,
    ratio,
    mask_token_id,
    noise_schedule,
    seq_len=747 + 70,
    image_temperature=1.0,
    action_temperature=1.0,
    allowed_action_token_ids=None,
    allowed_image_token_ids=None,
    phase2_step=None,
    phase2_total=None,
    kv_attention_mask=None,
    prefix_next_logits=None,
    transfer_ratio=0.25,
    image_only=False,
    action_noise_schedule=None,
    action_argmax=False,
    defer_eoa_until_phase2_step=0,
    transition_stats=None,
):
    """Run one approximate dLLM-cached CALVIN denoise iteration."""
    base = model.model
    image_len = seq_len - 70
    action_len = 70
    device = input_ids.device

    if input_ids.shape[0] != 1:
        raise ValueError("dLLM V-verify currently supports batch size 1 only")
    if input_ids.shape[1] != seq_len or feature_cache.gen_len != seq_len:
        raise ValueError(
            "dLLM requires a full-prefix cache and an exact generated suffix "
            f"of length {seq_len}; got input={input_ids.shape[1]}, "
            f"cache={feature_cache.gen_len}"
        )
    if kv_attention_mask is None:
        raise ValueError("dLLM cached steps require a precomputed suffix attention mask")

    if not _eoa_deferral_active(
        phase2_step,
        defer_eoa_until_phase2_step,
    ):
        eoa_index_tuple = torch.where(input_ids_gen == 151845)
        if len(eoa_index_tuple[1]) > 0:
            eoa_index = int(eoa_index_tuple[1][0])
            if eoa_index < seq_len - 1:
                input_ids[:, -seq_len + eoa_index + 1:] = mask_token_id

    bsz = input_ids.shape[0]
    gen_len = feature_cache.gen_len
    prefix_len = feature_cache.prefix_len
    total_len = prefix_len + gen_len
    if image_only:
        action_rows = torch.empty(0, dtype=torch.long, device=device)
    else:
        action_rows = torch.arange(image_len, gen_len, device=device)
    num_replace = min(
        image_len,
        max(0, int(image_len * transfer_ratio)),
    )

    hidden_states = base.embed_tokens(input_ids)
    attn0 = base.layers[0].self_attn
    n_heads = attn0.num_heads
    n_kv = attn0.num_key_value_heads
    head_dim = attn0.head_dim
    n_rep = n_heads // n_kv
    cos, sin = attn0.rotary_emb(hidden_states, seq_len=total_len)

    for idx, layer in enumerate(base.layers):
        attn = layer.self_attn
        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)
        value_new = attn.v_proj(normed)

        if num_replace > 0:
            similarity = torch.nn.functional.cosine_similarity(
                value_new[:, :image_len].float(),
                feature_cache.v[idx][:, :image_len].float(),
                dim=-1,
            )
            image_rows = torch.topk(
                similarity[0],
                k=num_replace,
                largest=False,
            ).indices.sort().values
            rows = torch.cat([image_rows, action_rows])
        else:
            rows = action_rows
        feature_cache.v[idx] = value_new

        if rows.numel() == 0:
            hidden_states = residual + feature_cache.attn[idx]
            residual = hidden_states
            hidden_states = residual + feature_cache.mlp[idx]
            continue

        selected = normed.index_select(1, rows)
        query_states = attn.q_proj(selected).view(
            bsz,
            rows.numel(),
            n_heads,
            head_dim,
        ).transpose(1, 2)
        key_selected = attn.k_proj(selected).view(
            bsz,
            rows.numel(),
            n_kv,
            head_dim,
        ).transpose(1, 2)
        positions = (prefix_len + rows).unsqueeze(0)
        query_states, key_selected = apply_rotary_pos_emb(
            query_states,
            key_selected,
            cos,
            sin,
            positions,
        )
        feature_cache.k[idx].index_copy_(2, rows, key_selected)

        value_full = value_new.view(
            bsz,
            gen_len,
            n_kv,
            head_dim,
        ).transpose(1, 2)
        prefix_key, prefix_value = feature_cache.prefix_kv[idx][:2]
        key_states = repeat_kv(
            torch.cat([prefix_key, feature_cache.k[idx]], dim=2),
            n_rep,
        )
        value_states = repeat_kv(
            torch.cat([prefix_value, value_full], dim=2),
            n_rep,
        )
        attention_mask_rows = kv_attention_mask.index_select(2, rows)
        attention_output = torch.nn.functional.scaled_dot_product_attention(
            query_states.contiguous(),
            key_states.contiguous(),
            value_states.contiguous(),
            attn_mask=attention_mask_rows,
            dropout_p=0.0,
            is_causal=False,
        )
        attention_output = attn.o_proj(
            attention_output.transpose(1, 2).reshape(
                bsz,
                rows.numel(),
                attn.hidden_size,
            )
        )
        feature_cache.attn[idx].index_copy_(1, rows, attention_output)
        hidden_states = residual + feature_cache.attn[idx]

        residual = hidden_states
        normed = layer.post_attention_layernorm(hidden_states)
        mlp_output = layer.mlp(normed.index_select(1, rows))
        feature_cache.mlp[idx].index_copy_(1, rows, mlp_output)
        hidden_states = residual + feature_cache.mlp[idx]

    hidden_states = base.norm(hidden_states)
    logits = model.lm_head(hidden_states)
    if prefix_next_logits is None:
        prefix_logit = torch.zeros_like(logits[:, :1, :])
    else:
        prefix_logit = prefix_next_logits.to(
            device=logits.device,
            dtype=logits.dtype,
        )
    logits = torch.cat([prefix_logit, logits[:, :seq_len - 1, :]], dim=1)

    if not image_only and allowed_action_token_ids is not None:
        _restrict_logits_to_allowed_ids_(
            logits[:, -action_len:, :],
            allowed_action_token_ids,
        )
    if allowed_image_token_ids is not None:
        _restrict_logits_to_allowed_ids_(
            logits[:, :-action_len, :],
            allowed_image_token_ids,
        )

    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))
    sampled_ids = torch.multinomial(
        sampled,
        1,
        generator=generator,
    )[:, 0].view(*logits.shape[:-1])
    if action_argmax and not image_only:
        # Greedy action decode; the multinomial above still consumes the same
        # RNG so image sampling is bit-identical to a non-argmax run.
        sampled_ids[:, image_len + 1:] = probs[:, image_len + 1:, :].argmax(dim=-1)

    unknown_map = input_ids_gen == mask_token_id
    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)
    if image_only:
        sampled_ids[:, image_len + 1:] = mask_token_id
    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(
        probs,
        -1,
        sampled_ids.long()[..., None],
    ).squeeze(-1)
    selected_probs = torch.where(
        unknown_map,
        selected_probs,
        torch.finfo(selected_probs.dtype).max,
    )

    image_mask_len = (image_len * mask_ratio).floor().unsqueeze(0).to(logits.device)
    if image_only:
        action_phase_ratio = 0.0
    elif phase2_total and phase2_total > 0:
        action_phase_ratio = (phase2_step + 1) / phase2_total
    else:
        action_phase_ratio = 1.0
    action_schedule = action_noise_schedule if action_noise_schedule is not None else noise_schedule
    action_mask_ratio = action_schedule(torch.tensor(action_phase_ratio))
    action_mask_len = (action_len * action_mask_ratio).floor().unsqueeze(0).to(logits.device)
    action_temperature = action_temperature * (1.0 - action_phase_ratio)

    image_unknown = unknown_map[:, :image_len].sum(dim=-1, keepdim=True)
    action_unknown = unknown_map[:, image_len + 1:].sum(dim=-1, keepdim=True)
    image_mask_len = torch.clamp(
        image_mask_len,
        min=torch.zeros_like(image_mask_len),
        max=image_unknown,
    )
    action_mask_len = torch.clamp(
        action_mask_len,
        min=torch.zeros_like(action_mask_len),
        max=action_unknown,
    )

    image_masking = mask_by_random_topk(
        image_mask_len,
        selected_probs[:, :image_len],
        image_temperature,
        generator=generator,
    )
    boa_keep = torch.zeros(
        unknown_map[:, image_len:image_len + 1].shape,
        dtype=torch.bool,
        device=unknown_map.device,
    )
    action_mask_len = torch.clamp(action_mask_len, max=68)
    if image_only:
        action_masking = torch.ones_like(unknown_map[:, image_len + 1:])
    else:
        deferred_eoa = deferred_eoa_positions(
            sampled_ids[:, image_len + 1:],
            eoa_token_id=151845,
            phase2_step=phase2_step,
            defer_until_step=defer_eoa_until_phase2_step,
        )
        action_masking = mask_by_random_topk(
            action_mask_len,
            selected_probs[:, image_len + 1:],
            action_temperature,
            generator=generator,
            force_lowest_mask=(
                deferred_eoa
                if _eoa_deferral_active(
                    phase2_step,
                    defer_eoa_until_phase2_step,
                )
                else None
            ),
            transition_stats=transition_stats,
        )

    image_temperature = image_temperature * (1.0 - ratio)
    masking = torch.cat([image_masking, boa_keep, action_masking], dim=1)
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)
    input_ids[:, -seq_len:] = input_ids_gen
    return (
        input_ids,
        input_ids_gen,
        (image_temperature, action_temperature),
        sampled_ids,
    )


def _resolve_image_horizon(image_horizon, total_steps):
    """Resolve the last image-reveal call without changing the action budget."""
    if image_horizon is None:
        return total_steps
    if (
        isinstance(image_horizon, bool)
        or not isinstance(image_horizon, int)
        or not 1 <= image_horizon <= total_steps
    ):
        raise ValueError("image_horizon must be an integer in [1, steps] or None")
    return image_horizon


def _image_noise_schedule_for_step(mask_schedule, step, total_steps, image_horizon):
    """Change only image reveal timing; keep the original temperature/RNG path.

    The denoisers still receive their original total-step ratio, used for
    ranking-temperature decay. Actions use their separate phase-2 schedule.
    Returning the original callable for the default horizon preserves the
    existing tensor arithmetic exactly.
    """
    if image_horizon == total_steps:
        return mask_schedule
    image_ratio = min(1.0 * (step + 1) / image_horizon, 1.0)

    def image_schedule(_ratio):
        return mask_schedule(torch.tensor(image_ratio))

    return image_schedule


class EmuVLAModel_i_ia_dis_2phase_decoupled(EmuVLAModel):
    def __init__(self,emu_hub,vq_hub,vision_hub,device,raw_calvin=True,use_jacobi_generate=False,window_size=1,use_mutil_maxnewtokens=False,**kwargs):
        super().__init__(
            emu_hub,
            vq_hub,
            vision_hub,
            device,
            raw_calvin,
            use_jacobi_generate,
            action_tokenizer_path=kwargs.get("action_tokenizer"),
        )
        self.window_size=window_size

        torch.set_printoptions(threshold=2000)
        self.vision_queue = Queue(maxsize=self.window_size)
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)
        self.use_mutil_maxnewtokens=use_mutil_maxnewtokens
        self.max_new_tokens=kwargs.get("max_new_tokens",747+70)
        self.predict_action_frames=kwargs.get("action_chunk",10)
        self.steps=kwargs.get("steps",72)
        self.image_steps_phase1=kwargs.get("image_steps_phase1",32)
        self.action_steps=kwargs.get("action_steps",28)
        self.image_steps=kwargs.get("image_steps",self.image_steps_phase1*2)
        # Independent image completion call; phase-2 action timing is unchanged.
        self.image_horizon = _resolve_image_horizon(
            kwargs.get("image_horizon"), self.steps
        )
        # Mask schedule for the phase-2 ACTION region only (image keeps cosine).
        # FAST tokens are DCT coefficients ordered low->high frequency, so a
        # front-loaded reveal (e.g. custom, or pow0.75 / pow0.5: many commits
        # early, few late) matches their energy compaction better than cosine,
        # which back-loads ~70% of the reveals into the last half of phase-2.
        self.action_noise_schedule=kwargs.get("action_noise_schedule","cosine")
        phase2_total=self.steps-self.image_steps_phase1
        self.defer_eoa_until_phase2_step = int(
            kwargs.get("defer_eoa_until_phase2_step", 0)
        )
        if self.defer_eoa_until_phase2_step < 0:
            raise ValueError("defer_eoa_until_phase2_step must be >= 0")
        if self.defer_eoa_until_phase2_step > 0 and not (
            0 < self.defer_eoa_until_phase2_step < phase2_total
        ):
            raise ValueError(
                "defer_eoa_until_phase2_step must be smaller than the "
                "positive phase-2 step count"
            )
        self.eoa_deferral_mode = "quota_preserving_rank_v1"
        self.eoa_commitments_deferred = 0
        self.eoa_defer_quota_overflows = 0
        if self.action_noise_schedule=="custom":
            if phase2_total<=0:
                raise ValueError(
                    "action_noise_schedule='custom' requires steps > image_steps_phase1"
                )
            self.action_mask_schedule=get_mask_chedule("custom",total_steps=phase2_total)
            rate=-(-70//phase2_total)
            fast_steps=70-(rate-1)*phase2_total
            print(
                f"[custom schedule] phase-2 action reveal over {phase2_total} steps: "
                f"{rate} tokens/step for {fast_steps} steps, "
                f"then {rate-1} tokens/step for {phase2_total-fast_steps} steps "
                f"(70-token logical span incl. BOA, so the first step reveals one fewer)"
            )
        else:
            self.action_mask_schedule=get_mask_chedule(self.action_noise_schedule)
        # MaskGIT-style ReMDM loop for phase-2 action tokens (shared with the
        # LIBERO evaluation): confidence-ordered reveal plus a bounded
        # lowest-confidence remask budget per step.
        self.remdm_strategy = kwargs.get("remdm_strategy", "none")
        self.remdm_temperature = float(kwargs.get("remdm_temperature", 1.0))
        _remdm_temp_end = kwargs.get("remdm_temperature_end", None)
        self.remdm_temperature_end = (
            None if _remdm_temp_end is None else float(_remdm_temp_end)
        )
        self.remdm_temperature_anneal = str(
            kwargs.get("remdm_temperature_anneal", "step")
        )
        self.remdm_loop_k = int(kwargs.get("remdm_loop_k", 2))
        self.remdm_loop_tail_freeze = int(kwargs.get("remdm_loop_tail_freeze", 3))
        self.remdm_loop_start_step = int(kwargs.get("remdm_loop_start_step", 0))
        self.remdm_loop_criterion = str(
            kwargs.get("remdm_loop_criterion", "lowconf")
        )
        self.remdm_drop_delta = float(kwargs.get("remdm_drop_delta", 1.5))
        self.remdm_challenger_margin = float(
            kwargs.get("remdm_challenger_margin", 1.0)
        )
        self.remdm_aux_lowconf_k = int(kwargs.get("remdm_aux_lowconf_k", 0))
        self.remdm_min_age = int(kwargs.get("remdm_min_age", 3))
        self.action_reveal_order = str(
            kwargs.get("action_reveal_order", "confidence")
        )
        self.action_band_bonus = float(kwargs.get("action_band_bonus", 25.0))
        _bands = kwargs.get("action_bands", (14, 35))
        if isinstance(_bands, str):
            _bands = tuple(int(b) for b in _bands.split(",") if b.strip())
        self.action_bands = tuple(int(b) for b in _bands)
        self.action_argmax = bool(kwargs.get("action_argmax", False))
        if self.remdm_strategy not in {"none", "loop"}:
            raise ValueError("remdm_strategy must be one of: none, loop")
        if self.remdm_loop_criterion not in {"lowconf", "drop", "challenger"}:
            raise ValueError(
                "remdm_loop_criterion must be 'lowconf', 'drop' or 'challenger'"
            )
        if not math.isfinite(self.remdm_drop_delta) or self.remdm_drop_delta < 0:
            raise ValueError("remdm_drop_delta must be finite and >= 0")
        if (
            not math.isfinite(self.remdm_challenger_margin)
            or self.remdm_challenger_margin < 0
        ):
            raise ValueError("remdm_challenger_margin must be finite and >= 0")
        if self.remdm_aux_lowconf_k < 0:
            raise ValueError("remdm_aux_lowconf_k must be >= 0")
        if self.remdm_min_age < 0:
            raise ValueError("remdm_min_age must be >= 0")
        if self.action_reveal_order not in {"confidence", "coarse_to_fine"}:
            raise ValueError(
                "action_reveal_order must be 'confidence' or 'coarse_to_fine'"
            )
        # Coarse-to-fine: FAST tokens are low->high frequency by position, so
        # a band bonus makes the plan (band 0) commit before the details.
        self.action_band_bias = (
            band_confidence_bias(
                69, self.action_bands, self.action_band_bonus, device=self.device
            )
            if self.action_reveal_order == "coarse_to_fine"
            else None
        )
        if (
            not math.isfinite(self.remdm_temperature)
            or self.remdm_temperature <= 0.0
        ):
            raise ValueError("remdm_temperature must be finite and positive")
        if self.remdm_temperature_anneal not in {"step", "linear"}:
            raise ValueError(
                "remdm_temperature_anneal must be 'step' or 'linear'"
            )
        if self.remdm_temperature_end is not None:
            if (
                not math.isfinite(self.remdm_temperature_end)
                or self.remdm_temperature_end <= 0.0
            ):
                raise ValueError(
                    "remdm_temperature_end must be finite and positive"
                )
            if self.remdm_strategy == "none":
                raise ValueError(
                    "remdm_temperature_end requires remdm_strategy != 'none'"
                )
        if self.remdm_loop_k < 1:
            raise ValueError("remdm_loop_k must be >= 1")
        if self.remdm_loop_tail_freeze < 1:
            raise ValueError("remdm_loop_tail_freeze must be >= 1")
        if self.remdm_loop_start_step < 0:
            raise ValueError("remdm_loop_start_step must be >= 0")
        if self.remdm_strategy != "none" and not (
            0 <= self.image_steps_phase1 < self.steps
        ):
            raise ValueError("ReMDM requires at least one phase-2 action step")
        if (
            self.remdm_strategy == "loop"
            and self.remdm_loop_start_step
            >= self.steps - self.image_steps_phase1 - self.remdm_loop_tail_freeze
        ):
            print(
                "[remdm] WARNING: remdm_loop_start_step >= phase-2 steps - "
                "remdm_loop_tail_freeze; the loop window is empty and "
                "sampling degrades to the baseline sampler"
            )
        self.remdm_remasks = 0
        self.remdm_unmasks = 0
        self.debug_image=kwargs.get("debug_image",False)
        self.save_future_images = bool(kwargs.get("save_future_images", False))
        future_image_dir = kwargs.get("future_image_dir", None)
        if self.save_future_images and future_image_dir is None:
            raise ValueError(
                "save_future_images=True requires a future_image_dir"
            )
        self.future_image_dir = (
            Path(future_image_dir) if future_image_dir is not None else None
        )
        if self.future_image_dir is not None:
            self.future_image_dir.mkdir(parents=True, exist_ok=True)
        self.future_images_saved = 0
        self.future_image_save_failures = 0
        self.use_kv_cache=kwargs.get("use_kv_cache",True)
        legacy_dllm_cache = bool(kwargs.get("use_dllm_cache",False))
        self.use_dllm_cache_phase1 = bool(
            kwargs.get("use_dllm_cache_phase1",False)
        )
        self.use_dllm_cache_phase2 = (
            bool(kwargs.get("use_dllm_cache_phase2",False))
            or legacy_dllm_cache
        )
        self.use_dllm_cache = (
            self.use_dllm_cache_phase1
            or self.use_dllm_cache_phase2
        )
        # Avoid the full FP32 vocabulary tensor only for this opt-in path;
        # other Emu3 evaluators retain their existing inference dtype.
        self.model.keep_inference_logits_in_model_dtype = self.use_dllm_cache
        self.dllm_refresh_interval=max(
            1,
            int(kwargs.get("dllm_refresh_interval",4)),
        )
        self.dllm_transfer_ratio=float(kwargs.get("dllm_transfer_ratio",0.25))
        if not 0.0 <= self.dllm_transfer_ratio <= 1.0:
            raise ValueError("dllm_transfer_ratio must be in [0, 1]")
        if self.use_dllm_cache and not 0 <= self.image_steps_phase1 <= self.steps:
            raise ValueError(
                "dLLM cache requires 0 <= image_steps_phase1 <= steps"
            )
        if self.use_dllm_cache_phase1 and self.image_steps_phase1 == 0:
            raise ValueError(
                "phase-1 dLLM cache requires image_steps_phase1 > 0"
            )
        if self.use_dllm_cache_phase2 and self.image_steps_phase1 == self.steps:
            raise ValueError(
                "phase-2 dLLM cache requires image_steps_phase1 < steps"
            )
        if self.remdm_strategy != "none" and self.use_dllm_cache:
            raise ValueError(
                "ReMDM does not yet support dLLM feature-cache denoising"
            )
        # Self-rewarding SMC (arXiv:2602.01849) over phase-2 action denoising:
        # N particles explore reveal trajectories in parallel, weighted by the
        # accumulated confidence of their committed action tokens.
        self.smc_particles = int(kwargs.get("smc_particles", 1))
        self.smc_resample_threshold = float(
            kwargs.get("smc_resample_threshold", 0.5)
        )
        self.smc_action_temperature = float(
            kwargs.get("smc_action_temperature", 1.0)
        )
        self.smc_resample_interval = int(kwargs.get("smc_resample_interval", 1))
        self.smc_weight_mode = str(kwargs.get("smc_weight_mode", "commit"))
        self.smc_blend_alpha = float(kwargs.get("smc_blend_alpha", 0.5))
        self.smc_shared_image = bool(kwargs.get("smc_shared_image", False))
        self.smc_hole_debit = str(kwargs.get("smc_hole_debit", "recommit"))
        self.smc_select_mode = str(kwargs.get("smc_select_mode", "argmax"))
        self.smc_select_temperature = float(
            kwargs.get("smc_select_temperature", 0.1)
        )
        self.smc_select_floor = float(kwargs.get("smc_select_floor", 0.15))
        self.smc_rejuvenate = str(kwargs.get("smc_rejuvenate", "off"))
        self.smc_rejuvenate_tokens = int(kwargs.get("smc_rejuvenate_tokens", 12))
        self.smc_rejuvenate_commit_cap = int(
            kwargs.get("smc_rejuvenate_commit_cap", 4)
        )
        if self.smc_hole_debit not in {"recommit", "remask"}:
            raise ValueError("smc_hole_debit must be 'recommit' or 'remask'")
        if self.smc_weight_mode not in {"commit", "state", "blend", "latest"}:
            raise ValueError(
                "smc_weight_mode must be 'commit', 'state', 'blend' or 'latest'"
            )
        if not 0.0 <= self.smc_blend_alpha <= 1.0:
            raise ValueError("smc_blend_alpha must be in [0, 1]")
        if self.smc_particles < 1:
            raise ValueError("smc_particles must be >= 1")
        if self.smc_resample_interval < 1:
            raise ValueError("smc_resample_interval must be >= 1")
        if not 0.0 < self.smc_resample_threshold <= 1.0:
            raise ValueError("smc_resample_threshold must be in (0, 1]")
        if (
            not math.isfinite(self.smc_action_temperature)
            or self.smc_action_temperature <= 0.0
        ):
            raise ValueError("smc_action_temperature must be finite and positive")
        if self.smc_select_mode not in {"argmax", "sample"}:
            raise ValueError("smc_select_mode must be 'argmax' or 'sample'")
        if (
            not math.isfinite(self.smc_select_temperature)
            or self.smc_select_temperature <= 0.0
        ):
            raise ValueError(
                "smc_select_temperature must be finite and positive"
            )
        if (
            not math.isfinite(self.smc_select_floor)
            or self.smc_select_floor < 0.0
        ):
            raise ValueError("smc_select_floor must be finite and >= 0")
        if self.smc_rejuvenate not in {"off", "lowconf", "coarse"}:
            raise ValueError(
                "smc_rejuvenate must be 'off', 'lowconf' or 'coarse'"
            )
        if self.smc_rejuvenate_tokens < 1:
            raise ValueError("smc_rejuvenate_tokens must be >= 1")
        if self.smc_rejuvenate_commit_cap < 1:
            raise ValueError("smc_rejuvenate_commit_cap must be >= 1")
        if self.smc_particles > 1:
            if not 0 <= self.image_steps_phase1 < self.steps:
                raise ValueError(
                    "SMC particle sampling requires at least one phase-2 "
                    "action step"
                )
            if self.use_dllm_cache:
                raise ValueError(
                    "SMC particle sampling does not yet support dLLM "
                    "feature-cache denoising"
                )
            if self.smc_shared_image and not self.use_kv_cache:
                raise ValueError(
                    "smc_shared_image requires the prefix KV cache (the "
                    "two-pass split extends it with the image rows)"
                )
            if self.action_argmax:
                print(
                    "[smc] WARNING: --action_argmax limits particle diversity "
                    "to reveal-order and image-sampling noise"
                )
        if self.smc_particles <= 1 and self.smc_shared_image:
            print("[smc] smc_shared_image ignored with a single particle")
            self.smc_shared_image = False
        self.smc_resamples = 0
        self.smc_phase2_steps = 0
        self.smc_rejuvenation_events = 0
        self.smc_rejuvenated_tokens = 0
        # Park the ~0.6 GB vision tokenizer on CPU between the per-step encode
        # and the next env step; auto-enabled for particle runs where the
        # batched fp32 logits dominate the memory budget.
        self.offload_vision_tokenizer = bool(
            kwargs.get("offload_vision_tokenizer", False)
            or self.smc_particles > 1
        )
        self.dllm_cache_refreshes=0
        self.dllm_cache_skips=0
        self.dllm_cache_phase1_refreshes=0
        self.dllm_cache_phase1_skips=0
        self.dllm_cache_phase2_refreshes=0
        self.dllm_cache_phase2_skips=0
        self.kv_cache_hits=0
        self.kv_cache_misses=0
        self.kv_cache_prefix_tokens=0
        self.kv_cache_suffix_tokens=0
        self.count=0
        if self.use_dllm_cache and not self.use_kv_cache:
            print("[dllm-cache] disabled because the prefix KV cache is disabled")
        print("use EmuVLAModel_i_ia_dis_2phase_decoupled")
        print("self.window_size:",self.window_size)
        print("self.predict_action_frames:",self.predict_action_frames)
        print("self.max_new_tokens:",self.max_new_tokens)
        print("self.use_mutil_maxnewtokens:",self.use_mutil_maxnewtokens)
        print("self.use_jacobi_generate:",self.use_jacobi_generate)
        print("self.image_steps_phase1:",self.image_steps_phase1)
        print("self.image_steps:",self.image_steps)
        print("self.image_horizon:", self.image_horizon)
        print("action_noise_schedule:",self.action_noise_schedule)
        print(
            "defer_eoa_until_phase2_step:",
            self.defer_eoa_until_phase2_step,
        )
        print("eoa_deferral_mode:", self.eoa_deferral_mode)
        print("remdm_strategy:",self.remdm_strategy)
        print("remdm_temperature:",self.remdm_temperature)
        print("remdm_temperature_end:",self.remdm_temperature_end)
        print("remdm_temperature_anneal:",self.remdm_temperature_anneal)
        print("remdm_loop_k:",self.remdm_loop_k)
        print("remdm_loop_tail_freeze:",self.remdm_loop_tail_freeze)
        print("remdm_loop_start_step:",self.remdm_loop_start_step)
        print("remdm_loop_criterion:",self.remdm_loop_criterion)
        print("remdm_drop_delta:",self.remdm_drop_delta)
        print("action_argmax:",self.action_argmax)
        print("save_future_images:",self.save_future_images)
        print("future_image_dir:",self.future_image_dir)
        print("smc_particles:",self.smc_particles)
        print("smc_resample_threshold:",self.smc_resample_threshold)
        print("smc_action_temperature:",self.smc_action_temperature)
        print("smc_resample_interval:",self.smc_resample_interval)
        print("smc_weight_mode:",self.smc_weight_mode)
        print("smc_blend_alpha:",self.smc_blend_alpha)
        print("smc_hole_debit:",self.smc_hole_debit)
        print("smc_select_mode:",self.smc_select_mode)
        print("smc_select_temperature:",self.smc_select_temperature)
        print("smc_select_floor:",self.smc_select_floor)
        print("smc_rejuvenate:",self.smc_rejuvenate)
        print("smc_rejuvenate_tokens:",self.smc_rejuvenate_tokens)
        print("smc_rejuvenate_commit_cap:",self.smc_rejuvenate_commit_cap)
        print("smc_shared_image:",self.smc_shared_image)
        print("offload_vision_tokenizer:",self.offload_vision_tokenizer)
        print("use_kv_cache:",self.use_kv_cache)
        print("use_dllm_cache:",self.use_dllm_cache)
        print("use_dllm_cache_phase1:",self.use_dllm_cache_phase1)
        print("use_dllm_cache_phase2:",self.use_dllm_cache_phase2)
        print("dllm_refresh_interval:",self.dllm_refresh_interval)
        print("dllm_transfer_ratio:",self.dllm_transfer_ratio)
        self.particle_stats_path = kwargs.get("particle_stats_path", None)
        self._episode_info = None
        print("particle_stats_path:", self.particle_stats_path)


    def set_episode_info(self, sequence_i, subtask_i, subtask):
        self._episode_info = {
            "sequence": int(sequence_i),
            "position": int(subtask_i),
            "task": str(subtask),
        }

    def _save_future_image_prediction(self, generated_ids, selected_particle=0):
        """Decode and save the selected static-camera future prediction."""
        if not self.save_future_images:
            return

        try:
            row = generated_ids[0]
            image_starts = torch.where(row == self.img_token_id)[0]
            if image_starts.numel() == 0:
                raise ValueError("generated sequence has no <image> token")

            image_start = int(image_starts[0]) + 1
            image_ends = torch.where(row[image_start:] == self.eof_token_id)[0]
            if image_ends.numel() == 0:
                raise ValueError("generated sequence has no image <eof> token")
            image_end = image_start + int(image_ends[0])

            image_tokens = row[image_start:image_end] - self.bov_token_id
            if image_tokens.numel() != 25 * 25:
                raise ValueError(
                    "expected 625 static future-image tokens, got "
                    f"{image_tokens.numel()}"
                )
            if bool(((image_tokens < 0) | (image_tokens >= 32768)).any()):
                raise ValueError(
                    "future-image codebook indices must be in [0, 32767]"
                )

            decode_device = next(self.image_tokenizer.parameters()).device
            image_tokens = image_tokens.reshape(1, 25, 25).to(decode_device)
            with torch.no_grad():
                reconstruction = self.image_tokenizer.decode(image_tokens)
            images = self.image_processor.postprocess(reconstruction)["pixel_values"]
            if len(images) == 0:
                raise ValueError("vision tokenizer returned no decoded image")

            episode = self._episode_info or {}
            sequence = int(episode.get("sequence", -1))
            position = int(episode.get("position", -1))
            task = str(episode.get("task", "unknown"))
            safe_task = "".join(
                char if char.isalnum() or char in {"-", "_"} else "_"
                for char in task
            )
            output_dir = (
                self.future_image_dir
                / f"sequence_{sequence:04d}"
                / f"subtask_{position:02d}_{safe_task}"
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / (
                f"chunk_{self.rollout_step_counter:03d}"
                f"_particle_{int(selected_particle):02d}.png"
            )
            images[0].save(output_path)
            self.future_images_saved += 1
        except Exception as exc:
            self.future_image_save_failures += 1
            print(
                "[future-image] failed to save prediction for "
                f"episode={self._episode_info}, "
                f"chunk={self.rollout_step_counter}: {type(exc).__name__}: {exc}",
                flush=True,
            )

    def _rejuvenate_duplicates(
        self,
        input_ids,
        input_ids_gen,
        dup_mask,
        token_logprob,
        mask_token_id,
        seq_len,
    ):
        """Resample-move: remask committed action tokens on duplicate clones.

        Keeps one pristine copy per unique ancestor; duplicates re-decode the
        remasked positions independently over the remaining steps.  EOA and
        its tail stay committed so the executed-span semantics are unchanged.
        """
        image_len = seq_len - 70
        act_len = input_ids_gen.shape[1] - image_len - 1
        total = 0
        rows = torch.where(dup_mask)[0]
        for row in rows.tolist():
            act = input_ids_gen[row, image_len + 1:]
            committed = act != mask_token_id
            eoa_pos = torch.where(act == self.eoa_token_id)[0]
            span_end = int(eoa_pos[0]) if len(eoa_pos) > 0 else act_len
            eligible = committed.clone()
            eligible[span_end:] = False
            n_eligible = int(eligible.sum())
            if n_eligible == 0:
                continue
            k = min(self.smc_rejuvenate_tokens, n_eligible)
            idx_eligible = torch.where(eligible)[0]
            if self.smc_rejuvenate == 'coarse':
                chosen = idx_eligible[:k]
            else:
                conf = token_logprob[row][idx_eligible]
                order = torch.argsort(conf)
                chosen = idx_eligible[order[:k]]
            input_ids_gen[row, image_len + 1 + chosen] = mask_token_id
            input_ids[row, -seq_len + image_len + 1 + chosen] = mask_token_id
            total += int(k)
        return len(rows), total

    def _decode_particle_row(self, row_ids, last_token_id):
        """FAST-decode one particle row; None when the row is undecodable."""
        boa = torch.where(row_ids == self.boa_token_id)[0]
        if len(boa) == 0:
            return None
        start = int(boa[0]) + 1
        eoa = torch.where(row_ids == self.eoa_token_id)[0]
        eoa = eoa[eoa >= start]
        eoa_found = len(eoa) > 0
        end = int(eoa[0]) if eoa_found else row_ids.shape[0]
        tokens = row_ids[start:end]
        if tokens.numel() == 0:
            return None
        try:
            processed = (last_token_id - tokens).unsqueeze(0)
            decoded = self.action_tokenizer.decode(
                processed,
                time_horizon=self.predict_action_frames,
                action_dim=self.action_dim,
            )
            action = torch.from_numpy(decoded[0])
        except Exception:
            return None
        if self.normalize_action:
            action = self.unnormalize_action(action)
        if action.ndim < 2 or action.shape[-1] != self.action_dim:
            return None
        motion = float(action[..., :3].abs().mean())
        gripper = [1 if float(g) > 0 else -1 for g in action[..., -1].reshape(-1)]
        return motion, gripper, int(tokens.numel()), eoa_found

    def _log_particle_stats(
        self,
        particle_pool,
        particle_scores,
        selected,
        last_token_id,
        select_probs=None,
        pool_info=None,
        first_commit=None,
        log_image_commits=False,
        drop_info=None,
    ):
        """Append one JSONL record per chunk; diagnostics only, never raises."""
        try:
            scores = (
                particle_scores.detach().float().cpu().tolist()
                if particle_scores is not None
                else None
            )
            particles = []
            for i in range(particle_pool.shape[0]):
                info = {
                    "score": (
                        round(scores[i], 4) if scores is not None else None
                    ),
                }
                decoded = self._decode_particle_row(
                    particle_pool[i].detach().cpu(), last_token_id
                )
                if decoded is None:
                    info["decode_ok"] = False
                else:
                    motion, gripper, n_tokens, eoa_found = decoded
                    info.update({
                        "decode_ok": True,
                        "motion": round(motion, 5),
                        "gripper": gripper,
                        "action_tokens": n_tokens,
                        "eoa": eoa_found,
                    })
                particles.append(info)
            record = {
                "episode": self._episode_info,
                "chunk": int(self.rollout_step_counter),
                "selected": int(selected),
                "select_probs": (
                    [
                        round(float(x), 4)
                        for x in select_probs.detach().cpu().tolist()
                    ]
                    if select_probs is not None
                    else None
                ),
                "pool": pool_info,
                "first_commit": (
                    [
                        int(v - self.image_steps_phase1) if v >= 0 else -1
                        for v in first_commit[selected][-69:]
                        .detach()
                        .cpu()
                        .tolist()
                    ]
                    if first_commit is not None
                    else None
                ),
                "particles": particles,
            }
            if first_commit is not None and log_image_commits:
                row = particle_pool[selected].detach().cpu()
                img_pos = torch.where((row >= 151854) & (row < 184622))[0][:625]
                record["first_commit_image"] = (
                    first_commit[selected]
                    .detach()
                    .cpu()[img_pos]
                    .tolist()
                )
            if drop_info is not None:
                record["drop_steps"] = drop_info['steps']
                for name in ('ref', 'final_lp', 'max'):
                    t = drop_info[name]
                    record[f"drop_{name}"] = (
                        [round(float(x), 3) for x in t[selected].detach().cpu().tolist()]
                        if t is not None
                        else None
                    )
            with open(self.particle_stats_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as exc:
            print(f"[particle-stats] logging skipped: {exc}")


    @torch.inference_mode()
    def step(self, obs, goal):
        """Step function."""
        if self.debug_image:
            image = obs["rgb_obs"]["rgb_static"]
            image = Image.fromarray(image)
            image.save(f"./log/image_origin/obs_{self.count:03d}.jpg")
        image_code, gripper_code = self.preprocess(obs, goal, self.action_space)
        if self.offload_vision_tokenizer:
            # Frees ~0.6 GB for the particle denoise; preprocess reloads it
            # on the next env step.
            self.image_tokenizer = self.image_tokenizer.cpu()
            torch.cuda.empty_cache()

        prompt,neg_prompt = goal, ""

        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None

        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')

        if self.video_mode:
            kwargs = dict(
                    mode='VLA_Video',
                    padding="longest",
                )
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **kwargs)
        else:
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **self.kwargs)
            neg_inputs = self.processor.video_process(text=neg_prompt, video_tokens=video_code, gripper_tokens=gripper_code, context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt",**self.kwargs)

        if self.video_mode:
            self.add_image(pos_inputs)

            history = self.get_history()
            action_history = self.get_action_history()

            all_input_ids = []
            all_token_type_ids = []
            all_attention_mask = []

            all_input_ids.append(text_tokens['input_ids'])
            all_token_type_ids.append(text_tokens['token_type_ids'])
            all_attention_mask.append(text_tokens['attention_mask'])

            for i in range(len(history)):
                img_input_ids = history[i]['input_ids']
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                if i==0:
                    img_input_ids=img_input_ids[:,:-1]
                    img_token_type_ids=img_token_type_ids[:,:-1]
                    img_attention_mask=img_attention_mask[:,:-1]

                if i>0 and i < len(action_history)+1 and self.vision_queue.maxsize > 1:
                    print("len(action_history):",len(action_history))
                    act_input_ids = action_history[i-1]

                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)

                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    all_input_ids.append(img_input_ids)
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)

            concatenated_input_ids = torch.cat(all_input_ids, dim=1)
            concatenated_token_type_ids = torch.cat(all_token_type_ids, dim=1)
            concatenated_attention_mask = torch.cat(all_attention_mask, dim=1)

            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = concatenated_input_ids
            final_inputs['token_type_ids'] = concatenated_token_type_ids
            final_inputs['attention_mask'] = concatenated_attention_mask
        else:
            final_inputs = pos_inputs

        if self.use_fast:
            last_token_id = self.tokenizer.pad_token_id - 1
            allowed_action_token_ids=list(range(last_token_id - self.action_tokenizer.vocab_size + 1, last_token_id + 1)) + [self.eoa_token_id]
            allowed_image_token_ids = list(range(151854 , 184622))+\
            [self.img_token_id,self.eof_token_id]+\
            [16, 9, 15,17, 20]

            mask_schedule = get_mask_chedule("cosine")
            image_temperature = action_temperature = 1.0
            seq_len=747+70
            uncond_input_ids = None
            mask_token_id=151848
            top_k=None
            if (
                self.remdm_strategy != "none"
                and mask_token_id in allowed_action_token_ids
            ):
                raise ValueError(
                    "ReMDM clean candidates must exclude the mask token"
                )
            input_ids_gen = make_mask(history[0]['input_ids'], mask_token_id,mask_begin=151852,mask_end=151853,new_action_len=70).to(self.device)
            prefix_input_ids=final_inputs['input_ids'].to(self.device)
            # Shared-image SMC needs prefix_next_logits, so it rides the
            # full-prefix cache path (verified equal to no-cache, ~1e-6).
            if self.use_kv_cache and (self.use_dllm_cache or self.smc_shared_image):
                kv_cache = prepare_denoise_kv_cache_full(
                    self.model,
                    prefix_input_ids,
                )
            elif self.use_kv_cache:
                kv_cache = prepare_denoise_kv_cache(
                    self.model,
                    prefix_input_ids,
                )
            else:
                kv_cache = None

            full_prefix_cache = (
                kv_cache is not None
                and 'prefix_next_logits' in kv_cache
            )
            if kv_cache is not None:
                self.kv_cache_hits += 1
                self.kv_cache_prefix_tokens += kv_cache['cached_prefix_input_ids'].shape[1]
                if full_prefix_cache:
                    input_ids = input_ids_gen.clone().to(self.device)
                    kv_attention_mask = _cached_suffix_attention_mask(
                        self.model,
                        kv_cache['cached_prefix_input_ids'],
                        input_ids,
                    )
                else:
                    input_ids = torch.cat(
                        [kv_cache['bridge_input_ids'], input_ids_gen],
                        dim=1,
                    ).to(self.device)
                    kv_attention_mask = None
            else:
                input_ids=torch.cat([prefix_input_ids,input_ids_gen],dim=1).to(self.device)
                kv_attention_mask = None
                if self.use_kv_cache:
                    self.kv_cache_misses += 1

            # Vary the denoise seed across env steps: a fixed seed replays the
            # same reveal/remask template on every action chunk of the whole
            # evaluation (the thresholds are state-independent), while
            # 42 + rollout_step_counter stays reproducible across runs.
            generator = torch.Generator(device=self.device).manual_seed(
                42 + self.rollout_step_counter
            )
            phase2_total = self.steps - self.image_steps_phase1
            remdm_step_stats = {
                'remasked': 0,
                'unmasked': 0,
                'eoa_deferred': 0,
                'eoa_quota_overflow': 0,
            }
            smc_active = self.smc_particles > 1
            smc_log_weights = None
            smc_traj_logprob = None
            smc_traj_tokens = None
            smc_state_prev = None
            smc_state_count = None
            smc_pos_logprob = None
            smc_pos_active = None
            smc_cap = None
            first_commit_step = None
            drop_ref = None
            drop_active = None
            drop_max = None
            drop_last_lp = None
            drop_ref_masked = None
            drop_step_stats = []
            last_commit_step = None
            commit_age_next = None
            chunk_pool_info = {
                'resamples': 0,
                'unique_ancestors': None,
                'rejuv_rows': 0,
                'rejuv_tokens': 0,
            }
            smc_step_stats = (
                {}
                if (
                    smc_active
                    or self.particle_stats_path is not None
                    or self.remdm_loop_criterion in ('drop', 'challenger')
                    or self.remdm_aux_lowconf_k > 0
                )
                else None
            )
            dllm_active_phase1 = self.use_dllm_cache_phase1 and full_prefix_cache
            dllm_active_phase2 = self.use_dllm_cache_phase2 and full_prefix_cache
            dllm_feature_cache = None

            with torch.no_grad():
                if torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                total_steps=self.steps
                eoa_index=None
                for step in range(total_steps):
                    ratio = 1.0 * (step + 1) / total_steps
                    image_only = (step < self.image_steps_phase1)
                    phase2_step = step - self.image_steps_phase1 if not image_only else None
                    noise_schedule = _image_noise_schedule_for_step(
                        mask_schedule, step, total_steps, self.image_horizon
                    )
                    if smc_active and not image_only and input_ids.shape[0] == 1:
                        # SR-SMC fork at phase-2 start: per-particle suffix
                        # state, shared read-only prefix KV via broadcast
                        # views (phase 1 stays single-trajectory).  In
                        # shared-image mode the KV and mask stay batch-1; the
                        # denoiser broadcasts its own per-step extended cache.
                        n_particles = self.smc_particles
                        input_ids = input_ids.repeat(n_particles, 1)
                        input_ids_gen = input_ids_gen.repeat(n_particles, 1)
                        if not self.smc_shared_image:
                            if kv_attention_mask is not None:
                                kv_attention_mask = kv_attention_mask.expand(
                                    n_particles, *kv_attention_mask.shape[1:]
                                )
                            kv_cache = _expand_kv_cache_batch(kv_cache, n_particles)
                        smc_log_weights = torch.zeros(
                            n_particles,
                            device=self.device,
                            dtype=torch.float32,
                        )
                        smc_traj_logprob = torch.zeros_like(smc_log_weights)
                        smc_traj_tokens = torch.zeros_like(smc_log_weights)
                    if kv_cache is not None:
                        self.kv_cache_suffix_tokens += input_ids.shape[1]

                    if not image_only and phase2_step == 0:
                        dllm_feature_cache = None
                    dllm_active = (
                        dllm_active_phase1
                        if image_only
                        else dllm_active_phase2
                    )
                    dllm_phase_step = step if image_only else phase2_step
                    dllm_refresh = (
                        dllm_active
                        and dllm_phase_step % self.dllm_refresh_interval == 0
                    )
                    dllm_cached_step = (
                        dllm_active
                        and not dllm_refresh
                        and dllm_feature_cache is not None
                        and dllm_feature_cache.ready
                    )

                    if dllm_cached_step:
                        input_ids, input_ids_gen, temperatures, sampled_ids = denoise_2phase_dllm_cached(
                            self.model,
                            input_ids,
                            input_ids_gen,
                            dllm_feature_cache,
                            generator,
                            ratio,
                            mask_token_id,
                            noise_schedule,
                            seq_len,
                            image_temperature,
                            action_temperature,
                            allowed_action_token_ids,
                            allowed_image_token_ids,
                            phase2_step=phase2_step,
                            phase2_total=phase2_total,
                            kv_attention_mask=kv_attention_mask,
                            prefix_next_logits=kv_cache['prefix_next_logits'],
                            transfer_ratio=self.dllm_transfer_ratio,
                            image_only=image_only,
                            action_noise_schedule=self.action_mask_schedule,
                            action_argmax=self.action_argmax,
                            defer_eoa_until_phase2_step=(
                                self.defer_eoa_until_phase2_step
                            ),
                            transition_stats=remdm_step_stats,
                        )
                        image_temperature, action_temperature = temperatures
                        self.dllm_cache_skips += 1
                        if image_only:
                            self.dllm_cache_phase1_skips += 1
                        else:
                            self.dllm_cache_phase2_skips += 1
                    else:
                        def _joint_step():
                            return denoise_2phase_decoupled(
                                self.model,
                                input_ids,
                                input_ids_gen,
                                None,
                                generator,
                                ratio,
                                mask_token_id,
                                noise_schedule,
                                seq_len,
                                image_temperature,
                                action_temperature,
                                allowed_action_token_ids,
                                allowed_image_token_ids,
                                image_only=image_only,
                                step_info={'step': step, 'total': total_steps},
                                phase2_step=phase2_step,
                                phase2_total=phase2_total,
                                past_key_values=kv_cache['past_key_values'] if kv_cache is not None else None,
                                cached_prefix_input_ids=kv_cache['cached_prefix_input_ids'] if kv_cache is not None else None,
                                kv_attention_mask=kv_attention_mask,
                                prefix_next_logits=kv_cache.get('prefix_next_logits') if kv_cache is not None else None,
                                action_noise_schedule=self.action_mask_schedule,
                                defer_eoa_until_phase2_step=(
                                    self.defer_eoa_until_phase2_step
                                ),
                                remdm_strategy=self.remdm_strategy,
                                remdm_temperature=self.remdm_temperature,
                                remdm_temperature_end=self.remdm_temperature_end,
                                remdm_temperature_anneal=self.remdm_temperature_anneal,
                                remdm_loop_k=self.remdm_loop_k,
                                remdm_loop_tail_freeze=self.remdm_loop_tail_freeze,
                                remdm_loop_start_step=self.remdm_loop_start_step,
                                remdm_loop_criterion=self.remdm_loop_criterion,
                                remdm_drop_delta=self.remdm_drop_delta,
                                remdm_drop_ref=drop_ref_masked,
                                remdm_challenger_margin=self.remdm_challenger_margin,
                                remdm_aux_lowconf_k=self.remdm_aux_lowconf_k,
                                remdm_min_age=self.remdm_min_age,
                                remdm_commit_age=commit_age_next,
                                action_band_bias=self.action_band_bias,
                                remdm_stats=remdm_step_stats,
                                smc_stats=smc_step_stats,
                                smc_action_temperature=self.smc_action_temperature,
                                smc_commit_cap=smc_cap,
                                smc_shared_image=self.smc_shared_image,
                                action_argmax=self.action_argmax,
                            )

                        if dllm_refresh:
                            if dllm_feature_cache is None:
                                dllm_feature_cache = DllmFeatureCache(
                                    self.model,
                                    kv_cache['past_key_values'],
                                    kv_cache['cached_prefix_input_ids'].shape[1],
                                    seq_len,
                                )
                            input_ids, input_ids_gen, temperatures, sampled_ids = (
                                dllm_feature_cache.capture_refresh(_joint_step)
                            )
                            image_temperature, action_temperature = temperatures
                            self.dllm_cache_refreshes += 1
                            if image_only:
                                self.dllm_cache_phase1_refreshes += 1
                            else:
                                self.dllm_cache_phase2_refreshes += 1
                        else:
                            input_ids, input_ids_gen, temperatures, sampled_ids = _joint_step()
                            image_temperature, action_temperature = temperatures

                    gen_state = input_ids_gen != mask_token_id
                    if first_commit_step is None:
                        first_commit_step = torch.full_like(
                            gen_state, -1, dtype=torch.long
                        )
                    elif first_commit_step.shape[0] != gen_state.shape[0]:
                        # SMC fork: all particles inherit the shared phase-1 history.
                        first_commit_step = first_commit_step.repeat(
                            gen_state.shape[0], 1
                        )
                    newly = (first_commit_step < 0) & gen_state
                    first_commit_step[newly] = step

                    if not image_only and smc_step_stats is not None:
                        tok_lp = smc_step_stats.get('action_token_logprob')
                        new_commit = smc_step_stats.get('action_new_commit_mask')
                        committed = smc_step_stats.get('action_committed_mask')
                        if (
                            tok_lp is not None
                            and new_commit is not None
                            and committed is not None
                        ):
                            tok_lp = tok_lp.detach().float()
                            new_commit = new_commit.detach()
                            committed = committed.detach()
                            if drop_ref is None:
                                drop_ref = torch.zeros_like(tok_lp)
                                drop_active = torch.zeros_like(new_commit)
                                drop_max = torch.zeros_like(tok_lp)
                            elif drop_ref.shape[0] != tok_lp.shape[0]:
                                drop_ref = drop_ref.repeat(tok_lp.shape[0], 1)
                                drop_active = drop_active.repeat(tok_lp.shape[0], 1)
                                drop_max = drop_max.repeat(tok_lp.shape[0], 1)
                            drop_ref = torch.where(new_commit, tok_lp, drop_ref)
                            drop_active = (drop_active | new_commit) & committed
                            cur_drop = torch.where(
                                drop_active,
                                drop_ref - tok_lp,
                                torch.zeros_like(tok_lp),
                            )
                            drop_max = torch.maximum(drop_max, cur_drop)
                            drop_last_lp = tok_lp
                            row_drop = cur_drop[0]
                            row_active = drop_active[0]
                            n_act = int(row_active.sum())
                            if n_act:
                                d = row_drop[row_active]
                                drop_step_stats.append([
                                    int(phase2_step), n_act,
                                    int((d > 0.3).sum()),
                                    int((d > 0.7).sum()),
                                    int((d > 1.5).sum()),
                                    round(float(d.max()), 3),
                                    round(float(d.mean()), 4),
                                ])
                            else:
                                drop_step_stats.append(
                                    [int(phase2_step), 0, 0, 0, 0, 0.0, 0.0]
                                )
                            drop_ref_masked = torch.where(
                                drop_active,
                                drop_ref,
                                torch.full_like(drop_ref, float('-inf')),
                            )
                            # Last-commit ledger for the age gates: age at the
                            # next step = (phase2_step + 1) - last commit step.
                            if last_commit_step is None:
                                last_commit_step = torch.full_like(
                                    new_commit, -(10 ** 6), dtype=torch.long
                                )
                            elif last_commit_step.shape[0] != new_commit.shape[0]:
                                last_commit_step = last_commit_step.repeat(
                                    new_commit.shape[0], 1
                                )
                            last_commit_step = torch.where(
                                new_commit,
                                torch.full_like(last_commit_step, int(phase2_step)),
                                last_commit_step,
                            )
                            commit_age_next = (
                                int(phase2_step) + 1 - last_commit_step
                            )

                    if smc_active and smc_log_weights is not None and not image_only:
                        # SR-SMC re-weight, then resample ancestors on ESS
                        # collapse (Eq. 14) at the configured cadence.
                        # 'commit' accumulates confidence at commit time
                        # (Eq. 13); 'state' uses the potential ratio of the
                        # current committed-span likelihood; 'blend' mixes
                        # both so noisy early commit scores can be tempered
                        # by later-context re-scoring.
                        commit_inc = None
                        state_inc = None
                        if self.smc_weight_mode in ('state', 'blend'):
                            state_logprob = smc_step_stats.get('action_state_logprob')
                            state_count = smc_step_stats.get('action_state_count')
                            if state_logprob is not None:
                                state_logprob = state_logprob.detach().to(
                                    device=smc_log_weights.device,
                                    dtype=smc_log_weights.dtype,
                                )
                                prev = (
                                    smc_state_prev
                                    if smc_state_prev is not None
                                    else torch.zeros_like(state_logprob)
                                )
                                state_inc = state_logprob - prev
                                smc_state_prev = state_logprob
                            if state_count is not None:
                                smc_state_count = state_count.detach().to(
                                    device=smc_log_weights.device,
                                    dtype=smc_log_weights.dtype,
                                )
                        if self.smc_weight_mode in ('commit', 'blend'):
                            smc_increment = smc_step_stats.get('action_commit_logprob')
                            smc_count = smc_step_stats.get('action_commit_count')
                            if smc_increment is not None:
                                commit_inc = smc_increment.detach().to(
                                    device=smc_log_weights.device,
                                    dtype=smc_log_weights.dtype,
                                )
                                smc_traj_logprob += commit_inc
                            if smc_count is not None:
                                smc_traj_tokens += smc_count.detach().to(
                                    device=smc_traj_tokens.device,
                                    dtype=smc_traj_tokens.dtype,
                                )
                        if self.smc_weight_mode == 'commit':
                            if commit_inc is not None:
                                smc_log_weights += commit_inc
                        elif self.smc_weight_mode == 'state':
                            if state_inc is not None:
                                smc_log_weights += state_inc
                        elif self.smc_weight_mode == 'latest':
                            # Swap ledger.  smc_hole_debit picks when a
                            # remasked token's old commit confidence leaves
                            # the weight: 'recommit' holds it until the slot
                            # re-commits (atomic new-old swap); 'remask'
                            # debits immediately.  EOA-span shrink always
                            # debits immediately.
                            span_mask = smc_step_stats.get('action_span_mask')
                            new_commit = smc_step_stats.get('action_new_commit_mask')
                            committed_mask = smc_step_stats.get('action_committed_mask')
                            token_logprob = smc_step_stats.get('action_token_logprob')
                            if (
                                span_mask is not None
                                and new_commit is not None
                                and committed_mask is not None
                                and token_logprob is not None
                            ):
                                span_mask = span_mask.detach()
                                new_commit = new_commit.detach()
                                committed_mask = committed_mask.detach()
                                token_logprob = token_logprob.detach().to(
                                    device=smc_log_weights.device,
                                    dtype=smc_log_weights.dtype,
                                )
                                if smc_pos_logprob is None:
                                    smc_pos_logprob = torch.zeros_like(token_logprob)
                                    smc_pos_active = torch.zeros_like(span_mask)
                                if self.smc_hole_debit == 'remask':
                                    removed = smc_pos_active & ~span_mask
                                else:
                                    removed = (
                                        smc_pos_active & committed_mask & ~span_mask
                                    )
                                zeros = torch.zeros_like(token_logprob)
                                smc_log_weights += (
                                    torch.where(
                                        new_commit,
                                        token_logprob - smc_pos_logprob,
                                        zeros,
                                    ).sum(-1)
                                    - torch.where(removed, smc_pos_logprob, zeros).sum(-1)
                                )
                                smc_pos_logprob = torch.where(
                                    new_commit, token_logprob, smc_pos_logprob
                                )
                                smc_pos_logprob = torch.where(
                                    removed, zeros, smc_pos_logprob
                                )
                                smc_pos_active = (
                                    smc_pos_active | new_commit
                                ) & ~removed
                        else:
                            alpha = self.smc_blend_alpha
                            if commit_inc is not None:
                                smc_log_weights += alpha * commit_inc
                            if state_inc is not None:
                                smc_log_weights += (1.0 - alpha) * state_inc
                        self.smc_phase2_steps += 1
                        if (
                            step < total_steps - 1
                            and (phase2_step + 1) % self.smc_resample_interval == 0
                        ):
                            ess = smc_effective_sample_size(smc_log_weights)
                            if ess < self.smc_resample_threshold * self.smc_particles:
                                ancestor_idx = smc_resample_indices(
                                    smc_log_weights,
                                    generator=generator,
                                )
                                input_ids = input_ids[ancestor_idx]
                                input_ids_gen = input_ids_gen[ancestor_idx]
                                smc_traj_logprob = smc_traj_logprob[ancestor_idx]
                                smc_traj_tokens = smc_traj_tokens[ancestor_idx]
                                if smc_state_prev is not None:
                                    smc_state_prev = smc_state_prev[ancestor_idx]
                                if smc_state_count is not None:
                                    smc_state_count = smc_state_count[ancestor_idx]
                                if smc_pos_logprob is not None:
                                    smc_pos_logprob = smc_pos_logprob[ancestor_idx]
                                    smc_pos_active = smc_pos_active[ancestor_idx]
                                if smc_cap is not None:
                                    smc_cap = smc_cap[ancestor_idx]
                                if first_commit_step is not None:
                                    first_commit_step = first_commit_step[ancestor_idx]
                                if drop_ref is not None:
                                    drop_ref = drop_ref[ancestor_idx]
                                    drop_active = drop_active[ancestor_idx]
                                    drop_max = drop_max[ancestor_idx]
                                if drop_ref_masked is not None:
                                    drop_ref_masked = drop_ref_masked[ancestor_idx]
                                if last_commit_step is not None:
                                    last_commit_step = last_commit_step[ancestor_idx]
                                if commit_age_next is not None:
                                    commit_age_next = commit_age_next[ancestor_idx]
                                chunk_pool_info['resamples'] += 1
                                chunk_pool_info['unique_ancestors'] = int(
                                    torch.unique(ancestor_idx).numel()
                                )
                                if self.smc_rejuvenate != 'off':
                                    dup = torch.zeros_like(
                                        ancestor_idx, dtype=torch.bool
                                    )
                                    seen = set()
                                    for pos_i, anc in enumerate(
                                        ancestor_idx.tolist()
                                    ):
                                        if anc in seen:
                                            dup[pos_i] = True
                                        seen.add(anc)
                                    token_logprob = smc_step_stats.get(
                                        'action_token_logprob'
                                    )
                                    if bool(dup.any()) and token_logprob is not None:
                                        n_rows, n_tokens = self._rejuvenate_duplicates(
                                            input_ids,
                                            input_ids_gen,
                                            dup,
                                            token_logprob.detach()[ancestor_idx],
                                            mask_token_id,
                                            seq_len,
                                        )
                                        if n_tokens > 0:
                                            if smc_cap is None:
                                                smc_cap = torch.full(
                                                    (input_ids.shape[0], 1),
                                                    float('inf'),
                                                    device=input_ids.device,
                                                )
                                            smc_cap[dup] = float(
                                                self.smc_rejuvenate_commit_cap
                                            )
                                            chunk_pool_info['rejuv_rows'] += n_rows
                                            chunk_pool_info['rejuv_tokens'] += n_tokens
                                            self.smc_rejuvenation_events += 1
                                            self.smc_rejuvenated_tokens += n_tokens
                                smc_log_weights.zero_()
                                self.smc_resamples += 1
                self.remdm_remasks += int(remdm_step_stats['remasked'])
                self.remdm_unmasks += int(remdm_step_stats['unmasked'])
                self.eoa_commitments_deferred += int(
                    remdm_step_stats['eoa_deferred']
                )
                self.eoa_defer_quota_overflows += int(
                    remdm_step_stats['eoa_quota_overflow']
                )
                particle_scores = None
                selected_particle = 0
                select_probs = None
                if (
                    smc_active
                    and smc_traj_logprob is not None
                    and sampled_ids.shape[0] > 1
                ):
                    # Final SR-SMC selection: length-fair mean confidence over
                    # the executed span.  'state' scores the FINAL context's
                    # assessment; 'commit' the accumulated commit-time
                    # trajectory; 'blend' mixes both means.
                    commit_scores = smc_traj_logprob / smc_traj_tokens.clamp_min(1.0)
                    state_scores = None
                    if smc_state_prev is not None and smc_state_count is not None:
                        state_scores = smc_state_prev / smc_state_count.clamp_min(1.0)
                    if self.smc_weight_mode == 'state' and state_scores is not None:
                        smc_scores = state_scores
                    elif self.smc_weight_mode == 'blend' and state_scores is not None:
                        alpha = self.smc_blend_alpha
                        smc_scores = alpha * commit_scores + (1.0 - alpha) * state_scores
                    elif (
                        self.smc_weight_mode == 'latest'
                        and smc_pos_logprob is not None
                    ):
                        # Mean latest-commit confidence of the current composition.
                        smc_scores = smc_pos_logprob.sum(-1) / smc_pos_active.sum(
                            -1
                        ).float().clamp_min(1.0)
                    else:
                        smc_scores = commit_scores
                    if self.smc_select_mode == 'sample':
                        # Truncated posterior readout: draw among particles
                        # within `floor` nats/token of the leader so repeated
                        # visits to the same state execute decorrelated
                        # feasible attempts instead of the mode every time.
                        shifted = smc_scores - smc_scores.max()
                        feasible = shifted >= -self.smc_select_floor
                        sel_logits = shifted / self.smc_select_temperature
                        sel_logits = torch.where(
                            feasible,
                            sel_logits,
                            torch.full_like(sel_logits, float('-inf')),
                        )
                        select_probs = torch.softmax(sel_logits.float(), dim=0)
                        best_particle = int(
                            torch.multinomial(
                                select_probs, 1, generator=generator
                            ).item()
                        )
                    else:
                        best_particle = int(torch.argmax(smc_scores).item())
                    particle_scores = smc_scores
                    selected_particle = best_particle
                    outputs = sampled_ids[best_particle:best_particle + 1]
                else:
                    outputs = sampled_ids

                if torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                end = time.perf_counter()
                elapsed = end - start

                speed = (outputs.shape[-1])/elapsed
                self.inference_time.append(speed)
                if self.particle_stats_path is not None:
                    self._log_particle_stats(
                        sampled_ids,
                        particle_scores,
                        selected_particle,
                        last_token_id,
                        select_probs=select_probs,
                        pool_info=chunk_pool_info,
                        first_commit=first_commit_step,
                        log_image_commits=self.save_future_images,
                        drop_info=(
                            {
                                'steps': drop_step_stats,
                                'ref': drop_ref,
                                'final_lp': drop_last_lp,
                                'max': drop_max,
                            }
                            if drop_ref is not None
                            else None
                        ),
                    )

            eoa_token_index=torch.where(outputs==self.eoa_token_id)[1]
            if len(eoa_token_index) > 0:
                orig_outputs = outputs[:, :eoa_token_index[0]+1].clone()
                outputs = outputs[:, :eoa_token_index[0]+1]
            else:
                print("find no eoa")
                orig_outputs = outputs.clone()
                outputs = outputs

            boa_index=torch.where(outputs==torch.tensor(self.boa_token_id,dtype=outputs.dtype))
            eoa_index=torch.where(outputs==torch.tensor(self.eoa_token_id,dtype=outputs.dtype))
            self._save_future_image_prediction(
                outputs,
                selected_particle=selected_particle,
            )
            if self.debug_image:
                img_index=torch.where(outputs==torch.tensor(self.img_token_id,dtype=outputs.dtype))
                eof_index=torch.where(outputs==torch.tensor(self.eof_token_id,dtype=outputs.dtype))
                image_1=outputs[:,img_index[1][0]+1:eof_index[1][0]]-self.bov_token_id
                image_1=image_1.view(-1, 25,25).cpu()
                with torch.no_grad():
                    # Decode on whichever device the tokenizer currently
                    # occupies (CPU while offloaded).
                    image_1 = image_1.to(
                        next(self.image_tokenizer.parameters()).device
                    )
                    recon = self.image_tokenizer.decode(image_1)
                    recon_images = self.image_processor.postprocess(recon)["pixel_values"]
                for idx, im in enumerate(recon_images):
                    im.save(f"./log/image_dis/image_dis_{self.count:03d}.jpg")
                    self.count+=1

            if len(eoa_index[1])>0:
                outputs=outputs[:,boa_index[1][0]+1:eoa_index[1][0]]
                orig_outputs=orig_outputs[:,boa_index[1][0]+1:eoa_index[1][0]+1]
            else:
                print("find no eoa")
                outputs=outputs[:,boa_index[1][0]+1:]
                orig_outputs = torch.cat([outputs, torch.tensor(self.eoa_token_id,dtype=outputs.dtype,device=outputs.device).view(1,1)], dim=1)

            if outputs.shape[-1] > 70:
                print("outputs:", outputs)
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )
            action = torch.from_numpy(action_outputs[0])

            if self.video_mode:
                self.add_action(orig_outputs.detach().cpu())



        self.rollout_step_counter += 1

        if self.normalize_action:
            action = self.unnormalize_action(action)

        if action.ndim >= 2:
            action[..., -1] = torch.where(action[..., -1] > 0, 1, -1)
        else:
            action[-1] = 1 if action[-1] > 0 else -1

        if self.use_one_step:
            action_pred = np.array(action[0].to(torch.float32))
        else:
            action_pred = np.array(action.to(torch.float32))
        return action_pred

def _remdm_step_temperature(
    remdm_temperature,
    remdm_temperature_end,
    remdm_temperature_anneal,
    phase2_step,
    phase2_total,
    remdm_loop_tail_freeze,
):
    """Per-step action logits temperature; the base value when no anneal is set."""
    if (
        remdm_temperature_end is None
        or phase2_step is None
        or not phase2_total
    ):
        return remdm_temperature
    if remdm_temperature_anneal == 'linear':
        frac = phase2_step / max(phase2_total - 1, 1)
        return remdm_temperature + (remdm_temperature_end - remdm_temperature) * frac
    # 'step': base temperature while the loop can still repair commits, end
    # temperature inside the frozen tail where commits are final.
    if phase2_step >= phase2_total - remdm_loop_tail_freeze:
        return remdm_temperature_end
    return remdm_temperature


def _eoa_deferral_active(phase2_step, defer_eoa_until_phase2_step):
    return (
        defer_eoa_until_phase2_step > 0
        and phase2_step is not None
        and phase2_step < defer_eoa_until_phase2_step
    )


def _denoise_phase2_shared_image(
    model,
    input_ids,
    input_ids_gen,
    generator,
    ratio,
    mask_token_id,
    noise_schedule,
    seq_len,
    image_temperature,
    action_temperature,
    allowed_action_token_ids,
    allowed_image_token_ids,
    phase2_step,
    phase2_total,
    past_key_values,
    cached_prefix_input_ids,
    kv_attention_mask,
    prefix_next_logits,
    action_noise_schedule,
    defer_eoa_until_phase2_step,
    remdm_strategy,
    remdm_temperature,
    remdm_temperature_end,
    remdm_temperature_anneal,
    remdm_loop_k,
    remdm_loop_tail_freeze,
    remdm_loop_start_step,
    remdm_loop_criterion,
    remdm_drop_delta,
    remdm_drop_ref,
    remdm_stats,
    smc_stats,
    smc_action_temperature,
    smc_commit_cap,
    action_argmax,
    remdm_challenger_margin=1.0,
    remdm_aux_lowconf_k=0,
    remdm_min_age=0,
    remdm_commit_age=None,
    action_band_bias=None,
):
    """Phase-2 step with one shared image trajectory and per-particle actions.

    Valid because the blockwise mask gives image queries no action keys
    (information flows image -> action only), so the image denoise is
    action-independent: pass 1 runs it once at batch 1 and extends the prefix
    KV with the image rows; pass 2 denoises only the [BOA + action] rows per
    particle against broadcast views of that extended cache.  Temperature
    decay order mirrors the joint path: image decays after its reveal,
    action before.
    """
    num_particles = input_ids.shape[0]
    image_len = seq_len - 70
    act_len = 69
    prefix_len = cached_prefix_input_ids.shape[1]

    # ---- Pass 1 (batch 1): shared image denoise, extends the prefix KV ----
    image_in = input_ids[:1, :image_len]
    pass1_mask = kv_attention_mask[:, :, :image_len, :prefix_len + image_len]
    out1 = model(
        input_ids=image_in,
        attention_mask=pass1_mask.to(dtype=model.dtype),
        past_key_values=past_key_values,
        use_cache=True,
    )
    image_logits = torch.cat(
        [
            prefix_next_logits.to(
                device=out1['logits'].device, dtype=out1['logits'].dtype
            ),
            out1['logits'][:, :image_len - 1, :],
        ],
        dim=1,
    )
    if allowed_image_token_ids is not None:
        _restrict_logits_to_allowed_ids_(image_logits, allowed_image_token_ids)

    image_probs = image_logits.softmax(dim=-1)
    sampled_image_ids = torch.multinomial(
        image_probs.reshape(-1, image_logits.size(-1)),
        1,
        generator=generator,
    )[:, 0].view(1, image_len)
    image_gen = input_ids_gen[:1, :image_len]
    image_unknown = image_gen == mask_token_id
    sampled_image_ids = torch.where(image_unknown, sampled_image_ids, image_gen)
    image_sel = torch.gather(
        image_probs, -1, sampled_image_ids.long()[..., None]
    ).squeeze(-1)
    image_sel = torch.where(
        image_unknown, image_sel, torch.finfo(image_sel.dtype).max
    )

    mask_ratio = noise_schedule(torch.tensor(ratio))
    image_mask_len = (image_len * mask_ratio).floor().unsqueeze(0).to(image_logits.device)
    image_mask_len = torch.clamp(
        image_mask_len,
        min=torch.zeros_like(image_mask_len),
        max=image_unknown.sum(dim=-1, keepdim=True),
    )
    image_masking = mask_by_random_topk(
        image_mask_len, image_sel, image_temperature, generator=generator
    )

    # ---- Pass 2 (batch N): per-particle [BOA + action] rows ----
    ext_past = _expand_kv_cache_batch(
        {'past_key_values': out1['past_key_values']}, num_particles
    )['past_key_values']
    act_in = input_ids[:, image_len:]
    pass2_mask = kv_attention_mask[:, :, image_len:, :].expand(
        num_particles, -1, -1, -1
    )
    act_logits_full = forward(
        model,
        act_in,
        attention_mask=pass2_mask,
        past_key_values=ext_past,
        use_cache=True,
    )
    # Row i of pass-2 output predicts act position i (rows are BOA..act67).
    action_logits = act_logits_full[:, :act_len, :]
    if allowed_action_token_ids is not None:
        _restrict_logits_to_allowed_ids_(action_logits, allowed_action_token_ids)
    step_remdm_temperature = _remdm_step_temperature(
        remdm_temperature,
        remdm_temperature_end,
        remdm_temperature_anneal,
        phase2_step,
        phase2_total,
        remdm_loop_tail_freeze,
    )
    # Action tempering is independent of the remask strategy so a
    # --remdm_strategy none baseline can share the loop runs' temperature.
    if step_remdm_temperature != 1.0:
        action_logits.div_(step_remdm_temperature)
    if smc_stats is not None and smc_action_temperature != 1.0:
        action_logits.div_(smc_action_temperature)

    act_probs = action_logits.softmax(dim=-1)
    sampled_act = torch.multinomial(
        act_probs.reshape(-1, action_logits.size(-1)),
        1,
        generator=generator,
    )[:, 0].view(num_particles, act_len)
    if action_argmax:
        sampled_act = act_probs.argmax(dim=-1)
    act_gen = input_ids_gen[:, image_len + 1:]
    act_unknown = act_gen == mask_token_id
    sampled_act = torch.where(act_unknown, sampled_act, act_gen)
    deferred_eoa = deferred_eoa_positions(
        sampled_act,
        eoa_token_id=151845,
        phase2_step=phase2_step,
        defer_until_step=defer_eoa_until_phase2_step,
    )
    clean_act_probs = torch.gather(
        act_probs, -1, sampled_act.long()[..., None]
    ).squeeze(-1)
    act_sel = torch.where(
        act_unknown, clean_act_probs, torch.finfo(clean_act_probs.dtype).max
    )

    if phase2_total and phase2_total > 0:
        action_phase_ratio = (phase2_step + 1) / phase2_total
    else:
        action_phase_ratio = 1.0
    action_schedule = (
        action_noise_schedule if action_noise_schedule is not None else noise_schedule
    )
    action_mask_ratio = action_schedule(torch.tensor(action_phase_ratio))
    # 70-token logical span to match the joint path's schedule arithmetic.
    action_mask_len = (70 * action_mask_ratio).floor().unsqueeze(0).to(action_logits.device)
    action_temperature = action_temperature * (1.0 - action_phase_ratio)
    action_mask_len = torch.clamp(
        action_mask_len,
        min=torch.zeros_like(action_mask_len),
        max=act_unknown.sum(dim=-1, keepdim=True),
    )
    if smc_commit_cap is not None:
        # Resample-move debt guard: rejuvenated rows re-commit at most `cap`
        # tokens per step instead of bulk-committing the remasked backlog.
        action_mask_len = torch.maximum(
            action_mask_len,
            act_unknown.sum(dim=-1, keepdim=True).float() - smc_commit_cap,
        )
    action_mask_len = torch.clamp(action_mask_len, max=68)
    action_masking = mask_by_random_topk(
        action_mask_len,
        act_sel,
        action_temperature,
        generator=generator,
        force_lowest_mask=(
            deferred_eoa
            if _eoa_deferral_active(
                phase2_step,
                defer_eoa_until_phase2_step,
            )
            else None
        ),
        transition_stats=remdm_stats,
        confidence_bias=action_band_bias,
    )

    if remdm_strategy == 'loop':
        in_loop_window = (
            phase2_step is not None
            and phase2_total
            and remdm_loop_start_step <= phase2_step
            and phase2_step < phase2_total - remdm_loop_tail_freeze
        )
        if in_loop_window:
            # A pre-gate EOA must not freeze itself or its suffix out of the
            # repair candidate set.  Normally such an EOA never reaches the
            # committed state, but sanitizing here also repairs resumed or
            # externally supplied states that contain one.
            loop_current_ids = torch.where(
                deferred_eoa,
                torch.full_like(act_gen, mask_token_id),
                act_gen,
            )
            loop_remask = _loop_remask_select(
                loop_current_ids,
                clean_act_probs,
                criterion=remdm_loop_criterion,
                k=remdm_loop_k,
                mask_token_id=mask_token_id,
                drop_ref=remdm_drop_ref,
                drop_delta=remdm_drop_delta,
                best_logprob=(
                    torch.log(act_probs.max(dim=-1).values.float().clamp_min(1e-20))
                    if remdm_loop_criterion == 'challenger'
                    else None
                ),
                challenger_margin=remdm_challenger_margin,
                commit_age=remdm_commit_age,
                min_age=remdm_min_age,
                aux_lowconf_k=remdm_aux_lowconf_k,
            )
            action_masking = action_masking | loop_remask
            if remdm_stats is not None:
                remdm_stats['remasked'] = (
                    remdm_stats.get('remasked', 0) + loop_remask.sum()
                )

    if remdm_strategy == 'loop':
        if remdm_stats is not None:
            remdm_stats['unmasked'] = (
                remdm_stats.get('unmasked', 0)
                + (act_unknown & ~action_masking).sum()
            )

    if smc_stats is not None:
        act_committed = ~action_masking
        act_positions = torch.arange(
            act_len, device=sampled_act.device
        ).unsqueeze(0)
        eoa_committed = (sampled_act == 151845) & act_committed
        first_eoa = torch.where(
            eoa_committed,
            act_positions,
            torch.full_like(act_positions, act_len),
        ).min(dim=-1).values
        executed_span = act_positions <= first_eoa.unsqueeze(-1)
        newly_committed = act_unknown & act_committed & executed_span
        smc_stats['action_commit_logprob'] = smc_commit_log_prob(
            newly_committed, clean_act_probs
        )
        smc_stats['action_commit_count'] = newly_committed.sum(dim=-1)
        committed_span = act_committed & executed_span
        smc_stats['action_state_logprob'] = smc_commit_log_prob(
            committed_span, clean_act_probs
        )
        smc_stats['action_state_count'] = committed_span.sum(dim=-1)
        # Per-position materials for the 'latest' swap ledger.
        smc_stats['action_span_mask'] = committed_span
        smc_stats['action_new_commit_mask'] = newly_committed
        smc_stats['action_committed_mask'] = act_committed
        smc_stats['action_token_logprob'] = torch.log(
            clean_act_probs.float().clamp_min(1e-20)
        )

    image_temperature = image_temperature * (1.0 - ratio)

    # ---- Reassemble full-width state (shared image broadcast to N rows) ----
    boa_col = input_ids_gen[:, image_len:image_len + 1]
    sampled_ids = torch.cat(
        [sampled_image_ids.expand(num_particles, -1), boa_col, sampled_act],
        dim=1,
    )
    masking = torch.cat(
        [
            image_masking.expand(num_particles, -1),
            torch.zeros_like(boa_col, dtype=torch.bool),
            action_masking,
        ],
        dim=1,
    )
    input_ids[:, -seq_len:] = torch.where(masking, mask_token_id, sampled_ids)
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)
    return input_ids, input_ids_gen, (image_temperature, action_temperature), sampled_ids


def denoise_2phase_decoupled(
    model,
    input_ids,
    input_ids_gen,
    attention_mask,
    generator,
    ratio,
    mask_token_id,
    noise_schedule,
    seq_len=747+70,
    # temperature=1,
    image_temperature=1.0,
    action_temperature=1.0,
    allowed_action_token_ids=None,
    allowed_image_token_ids=None,
    image_only=False,
    step_info=None,
    phase2_step=None,
    phase2_total=None,
    past_key_values=None,
    cached_prefix_input_ids=None,
    kv_attention_mask=None,
    prefix_next_logits=None,
    action_noise_schedule=None,
    remdm_strategy='none',
    remdm_temperature=1.0,
    remdm_temperature_end=None,
    remdm_temperature_anneal='step',
    remdm_loop_k=2,
    remdm_loop_tail_freeze=3,
    remdm_loop_start_step=0,
    remdm_loop_criterion='lowconf',
    remdm_drop_delta=1.5,
    remdm_drop_ref=None,
    remdm_stats=None,
    smc_stats=None,
    smc_action_temperature=1.0,
    smc_commit_cap=None,
    smc_shared_image=False,
    action_argmax=False,
    defer_eoa_until_phase2_step=0,
    remdm_challenger_margin=1.0,
    remdm_aux_lowconf_k=0,
    remdm_min_age=0,
    remdm_commit_age=None,
    action_band_bias=None,
):
    eoa_index=None
    # Per-row EOA scan so batched SMC particles never mask each other's tails
    # (single-row behavior is unchanged).
    if not _eoa_deferral_active(
        phase2_step,
        defer_eoa_until_phase2_step,
    ):
        eoa_rows, eoa_cols = torch.where(input_ids_gen == 151845)
        if eoa_rows.numel() > 0:
            eoa_index = eoa_cols[0]
            for row in torch.unique(eoa_rows):
                row_eoa_index = eoa_cols[eoa_rows == row][0]
                if row_eoa_index < seq_len - 1:
                    input_ids[row, -seq_len + row_eoa_index + 1:] = mask_token_id

    use_kv_cache = past_key_values is not None and cached_prefix_input_ids is not None
    if (
        smc_shared_image
        and not image_only
        and use_kv_cache
        and input_ids.shape[0] > 1
        and input_ids.shape[1] == seq_len
        and kv_attention_mask is not None
        and prefix_next_logits is not None
    ):
        return _denoise_phase2_shared_image(
            model,
            input_ids,
            input_ids_gen,
            generator,
            ratio,
            mask_token_id,
            noise_schedule,
            seq_len,
            image_temperature,
            action_temperature,
            allowed_action_token_ids,
            allowed_image_token_ids,
            phase2_step,
            phase2_total,
            past_key_values,
            cached_prefix_input_ids,
            kv_attention_mask,
            prefix_next_logits,
            action_noise_schedule,
            defer_eoa_until_phase2_step,
            remdm_strategy,
            remdm_temperature,
            remdm_temperature_end,
            remdm_temperature_anneal,
            remdm_loop_k,
            remdm_loop_tail_freeze,
            remdm_loop_start_step,
            remdm_loop_criterion,
            remdm_drop_delta,
            remdm_drop_ref,
            remdm_stats,
            smc_stats,
            smc_action_temperature,
            smc_commit_cap,
            action_argmax,
            remdm_challenger_margin=remdm_challenger_margin,
            remdm_aux_lowconf_k=remdm_aux_lowconf_k,
            remdm_min_age=remdm_min_age,
            remdm_commit_age=remdm_commit_age,
            action_band_bias=action_band_bias,
        )
    if use_kv_cache:
        if kv_attention_mask is None:
            kv_attention_mask = _cached_suffix_attention_mask(model, cached_prefix_input_ids, input_ids)
        logits = forward(
            model,
            input_ids,
            attention_mask=kv_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
    else:
        logits = forward(model, input_ids, attention_mask=attention_mask)

    full_prefix_cache = (
        use_kv_cache
        and prefix_next_logits is not None
        and input_ids.shape[1] == seq_len
    )
    if full_prefix_cache:
        prefix_logit = prefix_next_logits.to(
            device=logits.device,
            dtype=logits.dtype,
        )
        if logits.shape[0] > 1:
            # Particle batches: avoid torch.cat's second full-size fp32 copy
            # (~0.6 GB per particle transient).
            logits = _prepend_prefix_logit_(logits, prefix_logit, seq_len)
        else:
            logits = torch.cat(
                [prefix_logit, logits[:, :seq_len - 1, :]],
                dim=1,
            )
    else:
        logits = logits[:, -(seq_len + 1):-1, :]
        # Preserve the original CALVIN baseline numerics when dLLM/full-prefix
        # caching is not active.
        logits = logits.float()

    image_len = seq_len - 70
    action_len = 70
    if image_only:
        if allowed_image_token_ids is not None:
            _restrict_logits_to_allowed_ids_(
                logits[:,:-70,:],
                allowed_image_token_ids,
            )
    else:
        if allowed_action_token_ids is not None:
            _restrict_logits_to_allowed_ids_(
                logits[:,-70:,:],
                allowed_action_token_ids,
            )
        if allowed_image_token_ids is not None:
            _restrict_logits_to_allowed_ids_(
                logits[:,:-70,:],
                allowed_image_token_ids,
            )
        # ReMDM logits tempering is action-only; image sampling keeps the
        # original numerics (mirrors the LIBERO integration).
        step_remdm_temperature = _remdm_step_temperature(
            remdm_temperature,
            remdm_temperature_end,
            remdm_temperature_anneal,
            phase2_step,
            phase2_total,
            remdm_loop_tail_freeze,
        )
        if step_remdm_temperature != 1.0:
            logits[:, image_len + 1:, :].div_(step_remdm_temperature)
        # SMC action tempering is likewise action-only and independent of the
        # ReMDM flag, so SMC-only runs can still control sampling sharpness.
        if smc_stats is not None and smc_action_temperature != 1.0:
            logits[:, image_len + 1:, :].div_(smc_action_temperature)

    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))
    top_k=None
    if top_k is not None:
        topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)
        topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
        sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]
        sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])
    else:
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])
    if action_argmax and not image_only:
        # Greedy action decode; the multinomial above still consumes the same
        # RNG so image sampling is bit-identical to a non-argmax run.
        sampled_ids[:, image_len + 1:] = probs[:, image_len + 1:, :].argmax(dim=-1)

    unknown_map = input_ids_gen == mask_token_id
    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

    if image_only:
        sampled_ids[:, image_len+1:] = mask_token_id

    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])
    selected_probs = selected_probs.squeeze(-1)
    # Model probability of the token each position currently holds (the fresh
    # candidate at masked positions, the committed token elsewhere).  The loop
    # remask ranks committed positions by this before selected_probs is
    # saturated to +max below.
    clean_candidate_probs = selected_probs
    selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)

    if image_only:
        image_mask_len = (image_len * mask_ratio).floor().unsqueeze(0).to(logits.device)
        image_unknown_num = unknown_map[:, :image_len].sum(dim=-1, keepdim=True)
        image_mask_len = torch.clamp(image_mask_len, min=torch.zeros_like(image_mask_len), max=image_unknown_num)
        image_masking = mask_by_random_topk(image_mask_len, selected_probs[:, :image_len], image_temperature, generator=generator)
        boa_keep = torch.zeros_like(unknown_map[:, image_len:image_len+1])
        action_masking = torch.ones_like(unknown_map[:, image_len+1:])
    else:
        # Phase 2: image and action each denoise via independent mask_by_random_topk.
        # Image reveal may finish early when an image_horizon is configured.
        # action_ratio: from 0 to 1 over phase2 steps (starts at 0 when phase2 begins)
        image_mask_len = (image_len * mask_ratio).floor().unsqueeze(0).to(logits.device)
        if phase2_total and phase2_total > 0:
            action_phase_ratio = (phase2_step + 1) / phase2_total
        else:
            action_phase_ratio = 1.0
        action_schedule = action_noise_schedule if action_noise_schedule is not None else noise_schedule
        action_mask_ratio = action_schedule(torch.tensor(action_phase_ratio))
        action_mask_len = (action_len * action_mask_ratio).floor().unsqueeze(0).to(logits.device)
        action_temperature = action_temperature * (1.0 - action_phase_ratio)

        img_unknown = unknown_map[:, :image_len].sum(dim=-1, keepdim=True)
        act_unknown = unknown_map[:, image_len+1:].sum(dim=-1, keepdim=True)
        image_mask_len = torch.clamp(image_mask_len, min=torch.zeros_like(image_mask_len), max=img_unknown)
        action_mask_len = torch.clamp(action_mask_len, min=torch.zeros_like(action_mask_len), max=act_unknown)
        if smc_commit_cap is not None:
            # Resample-move debt guard (see shared-image path).
            action_mask_len = torch.maximum(
                action_mask_len, act_unknown.float() - smc_commit_cap
            )

        image_masking = mask_by_random_topk(image_mask_len, selected_probs[:, :image_len], image_temperature, generator=generator)
        boa_keep = torch.zeros(unknown_map[:, image_len:image_len+1].shape, dtype=torch.bool, device=unknown_map.device)
        # Clamp action_mask_len to [0, 68] to avoid gather OOB in mask_by_random_topk (max valid index for len=69).
        action_mask_len = torch.clamp(action_mask_len, max=68)
        act_ids = sampled_ids[:, image_len + 1:]
        deferred_eoa = deferred_eoa_positions(
            act_ids,
            eoa_token_id=151845,
            phase2_step=phase2_step,
            defer_until_step=defer_eoa_until_phase2_step,
        )
        action_masking = mask_by_random_topk(
            action_mask_len,
            selected_probs[:, image_len + 1:],
            action_temperature,
            generator=generator,
            force_lowest_mask=(
                deferred_eoa
                if _eoa_deferral_active(
                    phase2_step,
                    defer_eoa_until_phase2_step,
                )
                else None
            ),
            transition_stats=remdm_stats,
            confidence_bias=action_band_bias,
        )
        if remdm_strategy == 'loop':
            # MaskGIT-style ReMDM loop (paper App. D.4): keep the
            # confidence-ordered reveal above untouched and remask the k
            # lowest-confidence already-committed tokens; the absolute
            # mask-count schedule re-reveals them on later steps.  The
            # loop window is [remdm_loop_start_step, phase2_total -
            # remdm_loop_tail_freeze): a delayed start lets the reveal
            # schedule commit an undisturbed backbone first, and the
            # final steps never remask so every re-decode still has
            # reveal steps behind it.
            in_loop_window = (
                phase2_step is not None
                and phase2_total
                and remdm_loop_start_step <= phase2_step
                and phase2_step < phase2_total - remdm_loop_tail_freeze
            )
            if in_loop_window:
                loop_current_ids = torch.where(
                    deferred_eoa,
                    torch.full_like(
                        input_ids_gen[:, image_len + 1:],
                        mask_token_id,
                    ),
                    input_ids_gen[:, image_len + 1:],
                )
                loop_remask = _loop_remask_select(
                    loop_current_ids,
                    clean_candidate_probs[:, image_len + 1:],
                    criterion=remdm_loop_criterion,
                    k=remdm_loop_k,
                    mask_token_id=mask_token_id,
                    drop_ref=remdm_drop_ref,
                    drop_delta=remdm_drop_delta,
                    best_logprob=(
                        torch.log(
                            probs[:, image_len + 1:, :].max(dim=-1).values
                            .float().clamp_min(1e-20)
                        )
                        if remdm_loop_criterion == 'challenger'
                        else None
                    ),
                    challenger_margin=remdm_challenger_margin,
                    commit_age=remdm_commit_age,
                    min_age=remdm_min_age,
                    aux_lowconf_k=remdm_aux_lowconf_k,
                )
                action_masking = action_masking | loop_remask
                if remdm_stats is not None:
                    remdm_stats['remasked'] = (
                        remdm_stats.get('remasked', 0) + loop_remask.sum()
                    )

        if remdm_strategy == 'loop':
            if remdm_stats is not None:
                remdm_stats['unmasked'] = (
                    remdm_stats.get('unmasked', 0)
                    + (unknown_map[:, image_len + 1:] & ~action_masking).sum()
                )
        if smc_stats is not None:
            # SR-SMC incremental weight (paper Eq. 13): log confidence of the
            # action tokens committed this step, i.e. positions that were
            # masked and leave this step unmasked.  Positions beyond a row's
            # first committed EOA never reach the FAST decoder and the model
            # is usually very confident on that filler, so counting them
            # would bias resampling toward early-EOA particles; exclude them.
            act_committed = ~action_masking
            act_positions = torch.arange(
                act_ids.shape[1], device=act_ids.device
            ).unsqueeze(0)
            eoa_committed = (act_ids == 151845) & act_committed
            first_eoa = torch.where(
                eoa_committed,
                act_positions,
                torch.full_like(act_positions, act_ids.shape[1]),
            ).min(dim=-1).values
            executed_span = act_positions <= first_eoa.unsqueeze(-1)
            newly_committed = (
                unknown_map[:, image_len + 1:] & act_committed & executed_span
            )
            smc_stats['action_commit_logprob'] = smc_commit_log_prob(
                newly_committed,
                clean_candidate_probs[:, image_len + 1:],
            )
            smc_stats['action_commit_count'] = newly_committed.sum(dim=-1)
            # Current-state potential for the 'state' weight mode: the
            # model's present likelihood of every committed executed-span
            # token (re-scored under this step's context).
            committed_span = act_committed & executed_span
            smc_stats['action_state_logprob'] = smc_commit_log_prob(
                committed_span,
                clean_candidate_probs[:, image_len + 1:],
            )
            smc_stats['action_state_count'] = committed_span.sum(dim=-1)
            # Per-position materials for the 'latest' swap ledger.
            smc_stats['action_span_mask'] = committed_span
            smc_stats['action_new_commit_mask'] = newly_committed
            smc_stats['action_committed_mask'] = act_committed
            smc_stats['action_token_logprob'] = torch.log(
                clean_candidate_probs[:, image_len + 1:].float().clamp_min(1e-20)
            )

    image_temperature = image_temperature * (1.0 - ratio)
    masking = torch.cat([image_masking, boa_keep, action_masking], dim=1)

    # Note: apply_image_cap is disabled; image denoising proceeds to 100%.
    # if scheduler is not None:
    #     scheduler.step(masking, unknown_map, input_ids_gen, image_len, mask_token_id)

    input_ids[:, -seq_len:] = torch.where(masking, mask_token_id, sampled_ids)
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)

    # if step_info is not None:
    #     new_unknown_map = input_ids_gen == mask_token_id
    #     n_denoised_image = image_len - new_unknown_map[:, :image_len].sum().item()
    #     n_denoised_action = 69 - new_unknown_map[:, image_len+1:].sum().item()
    #     phase = "Phase1" if image_only else "Phase2"
    #     print(f"  [{phase} Step {step_info['step']+1}/{step_info['total']}] "
    #             f"image: {n_denoised_image}/{image_len} ({100*n_denoised_image/image_len:.1f}%), "
    #             f"action: {n_denoised_action}/69 ({100*n_denoised_action/69:.1f}%)")

    return input_ids, input_ids_gen, (image_temperature, action_temperature), sampled_ids



class DenoiseScheduler:
    def __init__(
        self,
        mode="baseline",
        image_len=747,
        action_len=70,
        image_cap_ratio=0.5,
    ):
        self.mode = mode
        self.image_len = image_len
        self.action_len = action_len
        self.image_cap_ratio = image_cap_ratio

    def apply_image_cap(self, masking, unknown_map, input_ids_gen, image_len, mask_token_id):
        already_revealed = (input_ids_gen[:, :image_len] != mask_token_id).sum(dim=-1)
        max_reveal = int(self.image_len * self.image_cap_ratio)
        batch_size = already_revealed.shape[0]
        for b in range(batch_size):
            n_revealed = already_revealed[b].item()
            if n_revealed >= max_reveal:
                # Cap reached: force all still-unknown image positions to stay masked,
                # keep already-revealed positions unchanged
                masking[b, :image_len] = masking[b, :image_len] | unknown_map[b, :image_len]

    def step(self, masking, unknown_map, input_ids_gen, image_len, mask_token_id):
        if self.mode == "image_cap":
            self.apply_image_cap(masking, unknown_map, input_ids_gen, image_len, mask_token_id)

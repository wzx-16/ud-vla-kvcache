import json
import math
import torch
import numpy as np
from queue import Queue
from PIL import Image

from transformers import AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
from transformers.generation import LogitsProcessorList, PrefixConstrainedLogitsProcessor, UnbatchedClassifierFreeGuidanceLogitsProcessor
import sys
# sys.path.append("/data/user/wsong890/user68/project/UniVLA/reference/Emu3")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).absolute().parents[3] / "Emu3"))
from emu3.mllm import Emu3Tokenizer, Emu3ForCausalLM, Emu3Processor
from emu3.mllm import Emu3MoE
from emu3.mllm.modeling_emu3 import (
    attn_mask_image_blocks_bidir_after_second,
    build_blockwise_attn_mask,
    build_blockwise_attn_mask_v3,
    apply_rotary_pos_emb,
    repeat_kv,
)
from transformers import LogitsProcessor
from emu3.sampling import get_mask_chedule

try:
    from .remdm_sampler import loop_remask_positions, remdm_step
except ImportError:
    # The LIBERO entry points also load this file as a top-level module.
    from remdm_sampler import loop_remask_positions, remdm_step

# Self-rewarding SMC particle bookkeeping (arXiv:2602.01849), shared with the
# CALVIN evaluation.
sys.path.append(str(Path(__file__).absolute().parents[1] / "calvin"))
from smc_sampler import (
    smc_commit_log_prob,
    smc_effective_sample_size,
    smc_resample_indices,
)

import time
import logging
import matplotlib.pyplot as plt
logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s - %(name)s - %(levelname)s - %(message)s]"
)
logger = logging.getLogger(__name__)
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

class EmuVLAModel:
    # model option
    def __init__(
        self,
        emu_hub,
        vq_hub,
        vision_hub,
        device,
        fast_path="/data/user/wsong890/user68/project/UniVLA/pretrain/fast",
    ):

        self.emu_hub = emu_hub
        self.vq_hub = vq_hub
        self.vision_hub = vision_hub
        self.device = device

        ## hard code here
        self.window_size = 2
        self.predict_action_frames = 10
        self.context_frames = 1
        self.predict_frames = 1
        self.action_dim = 7
        self.use_gripper = True
        self.use_fast = True
        self.use_one_step = False
        # self.eoa_token_id = 151845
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
        self.use_cot = False  # always disable CoT
        self.fast_path = fast_path

        self.video_mode = True
    
        # load model and tokenizer
        self.init_config(device=device)
        self.image_processor.min_pixels = 80 * 80

        self.kwargs = dict(
            mode='VLA',
            padding="longest",
        )
        if self.use_fast:
            self.GENERATION_CONFIG = GenerationConfig(
                    pad_token_id=self.model.config.pad_token_id,
                    bos_token_id=self.model.config.bos_token_id,
                    eos_token_id=self.eoa_token_id,
                    do_sample=False,
                    use_cache=True,
                )
        else:
            self.GENERATION_CONFIG = GenerationConfig(
                use_cache=True,
                eos_token_id=self.model.config.eos_token_id,
                pad_token_id=self.model.config.pad_token_id,
                max_new_tokens=800,
                do_sample=True,
                top_k=2048,
                temperature=0.8,
            )

    def init_config(self, device):
        
        self.model = Emu3MoE.from_pretrained(
            self.emu_hub,
            torch_dtype=torch.bfloat16,
            attn_implementation=None,
            trust_remote_code=True,
        )
        # self.model = Emu3MoE.from_pretrained(
        #     self.emu_hub,
        #     torch_dtype=torch.bfloat16,
        #     attn_implementation="flash_attention_2",
        #     trust_remote_code=True,
        # )
        self.model.to(device).eval()

        self.tokenizer = Emu3Tokenizer.from_pretrained(
            self.vq_hub,#文本tokenizer
            model_max_length=self.model.config.max_position_embeddings,
            padding_side="right",
            use_fast=False,
        )
        self.image_processor = AutoImageProcessor.from_pretrained(self.vision_hub, trust_remote_code=True)
        self.image_tokenizer = AutoModel.from_pretrained(self.vision_hub, trust_remote_code=True).to(device).eval()#图像tokenizer
        self.processor = Emu3Processor(self.image_processor, self.image_tokenizer, self.tokenizer)

        # fast tokenization
        # fast_path = "/data/user/wsong890/user68/project/UniVLA/pretrain/fast"
        self.action_tokenizer = AutoProcessor.from_pretrained(self.fast_path, trust_remote_code=True)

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

    def preprocess(self, image,img_size=(200,200),wrist_img_size=(200,200)):
        # preprocess image
        self.image_tokenizer = self.image_tokenizer.to(self.device)
        agent_view = image['full_image']
        agent_view = Image.fromarray(agent_view)
        # agent_view = agent_view.resize((200, 200))
        agent_view = agent_view.resize(img_size)
        image_x = self.image_processor(agent_view, return_tensors="pt")["pixel_values"].cuda()
        image_code = self.image_tokenizer.encode(image_x)

        gripper_code = None
        if "wrist_image" in image:
            gripper_view = image['wrist_image']
            gripper_view = Image.fromarray(gripper_view)
            # gripper_view = gripper_view.resize((200, 200))
            gripper_view = gripper_view.resize(wrist_img_size)
            gripper_x = self.image_processor(gripper_view, return_tensors="pt")["pixel_values"].cuda()  
            gripper_code = self.image_tokenizer.encode(gripper_x)

        return (
            image_code,
            gripper_code,
        )

    def step(self, image, goal):
        input_dict = dict()
        
        image_code, gripper_code = self.preprocess(image)

        prompt,neg_prompt = goal,""

        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None

        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')
        # print("self.video_mode",self.video_mode)
        if self.video_mode:
            kwargs = dict(
                    mode='VLA_Video',
                    padding="longest",
                )
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **kwargs)
        else:
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **self.kwargs)
        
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
                img_input_ids = history[i]['input_ids']
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                
                # 对应的动作
                if i < len(action_history):
                    act_input_ids = action_history[i]
                    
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
            last_token_id = self.tokenizer.pad_token_id - 1
            allowed_token_ids = list(range(last_token_id - self.action_tokenizer.vocab_size + 1, last_token_id + 1)) + [self.eoa_token_id]
            action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            # print("final_inputs.input_ids:",final_inputs.input_ids)
            with torch.no_grad():
                outputs = self.model.generate(
                    final_inputs.input_ids.to(self.device),
                    self.GENERATION_CONFIG,
                    max_new_tokens=80,
                    logits_processor=[action_id_processor],
                    attention_mask=final_inputs.attention_mask.to(self.device),
                )
            # omit the eoa token
            orig_outputs = outputs[:, final_inputs.input_ids.shape[-1]:]
            outputs = outputs[:, final_inputs.input_ids.shape[-1]:-1]
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )
            action = action_outputs[0]
            # print("action:",action)
            if self.video_mode:
                self.add_action(orig_outputs.detach().cpu())

        else:
            pass
        
        # unnormalize action
        action = self.unormalize_action(action)
        # print("action:",action)

        # NOTE(zbzhu): Flip the gripper action here
        # refer to https://github.com/openvla/openvla/blob/1b024f242eda833dc8e321953f25cfd5f3d2f76d/experiments/robot/libero/run_libero_eval.py#L225
        action[..., -1] = np.where(action[..., -1] > 0, 1, -1)

        
        if self.use_one_step:
            # only one step
            action_pred = action[0:1]
        else:
            # action chunk
            action_pred = action
        
        if self.use_cot:
            return action_pred, thought
        else:
            return action_pred
    
    def unormalize_action(self, action):
        action_high = np.array([
            0.93712500009996,
            0.86775000009256,
            0.93712500009996,
            0.13175314309916836,
            0.19275000005139997,
            0.3353504997073735,
            0.9996000000999599
        ])
        action_low = np.array([
            -0.7046250000751599,
            -0.80100000008544,
            -0.9375000001,
            -0.11467779149968735,
            -0.16395000004372,
            -0.2240490058320433,
            -1.0000000001
        ])
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action


class EmuVLAModel_i_ia_dis(EmuVLAModel):
    def __init__(self,emu_hub,vq_hub,vision_hub,device,window_size=1,fast_path="/data/user/wsong890/user68/project/UniVLA/pretrain/fast",**kwargs):
        super().__init__(emu_hub,vq_hub,vision_hub,device,fast_path)
        self.window_size=window_size
        
        torch.set_printoptions(threshold=2000)
        self.vision_queue = Queue(maxsize=self.window_size)  
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)
        # self.use_mutil_maxnewtokens=use_mutil_maxnewtokens
        
        self.predict_action_frames=kwargs.get("action_chunk",10)
        self.steps=kwargs.get("denoise_steps",72)
        self.inference_time=[]
        self.debug_image=kwargs.get("debug_image",False)
        self.debug_score=kwargs.get("debug_score",False)
        # self.debug_score=True
        # self.debug_image=True
        self.count=0
        self.use_norm_single=kwargs.get("use_norm_single",False)
        self.max_action_len=kwargs.get("max_action_len",70)
        self.max_new_tokens=kwargs.get("max_new_tokens",747+self.max_action_len)
        self.img_size=kwargs.get("img_size",(200,200))
        self.wrist_img_size=kwargs.get("wrist_img_size",(80,80))
        self.action_decay_rate=kwargs.get("action_decay_rate",None)
        self.mask_token_id=151848
        # self.action_decay_rate=0.75
        logger.info(f"self.window_size:{self.window_size}")
        logger.info(f"self.predict_action_frames:{self.predict_action_frames}")
        logger.info(f"self.max_new_tokens:{self.max_new_tokens}")
        logger.info(f"self.steps:{self.steps}")
        logger.info(f"self.action_decay_rate:{self.action_decay_rate}")
        logger.info(f"use video_mode:{self.video_mode}")
        logger.info(f"use_norm_single:{self.use_norm_single}")
        logger.info(f"max_action_len:{self.max_action_len}")
        logger.info(f"img_size:{self.img_size}")
        logger.info(f"wrist_img_size:{self.wrist_img_size}")
        logger.info(f"fast_path:{self.fast_path}")


    def step(self, image, goal):
        """Step function."""
        score_all=[]
        # preprocess observation
        image_code, gripper_code = self.preprocess(image,self.img_size,self.wrist_img_size)
        
        prompt,neg_prompt = goal,""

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
        
        if self.video_mode:
            # print("use video_mode")
            self.add_image(pos_inputs)
            
            #
            history = self.get_history() # 图片的
            action_history = self.get_action_history()

            #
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
                img_input_ids = history[i]['input_ids']#
                # print("img_input_ids.shape:", img_input_ids.shape)
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                if i==0 :#i2ia 
                    img_input_ids=img_input_ids[:,:-1] # 去掉EoI
                    img_token_type_ids=img_token_type_ids[:,:-1]
                    img_attention_mask=img_attention_mask[:,:-1]

                
                # 对应的动作
                if i>0 and i < len(action_history)+1 and self.vision_queue.maxsize > 1:
                    # print("len(action_history):",len(action_history))
                    # print("action_history[i-1]:",action_history[i-1])
                    act_input_ids = action_history[i-1]
                    # 
                    act_input_ids = torch.cat([act_input_ids, torch.full((1, self.max_action_len-1 - act_input_ids.shape[1]), self.mask_token_id, dtype=act_input_ids.dtype, device=act_input_ids.device)], dim=1)
                    # 
                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)
                    
                    # 交替添加图像和动作数据
                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    # 若没有对应的动作，添加图像数据
                    all_input_ids.append(img_input_ids) # text + image
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)
            # all_input_ids.append(img_input_ids)
            # all_token_type_ids.append(img_token_type_ids)
            # all_attention_mask.append(img_attention_mask)
            # 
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
            allowed_action_token_ids=list(range(last_token_id - self.action_tokenizer.vocab_size + 1, last_token_id + 1)) + [self.eoa_token_id] # 1025: FAST ids 0..vocab_size-1 map to last_token_id..last_token_id-vocab_size+1
            # allowed_image_token_ids = list(range(self.tokenizer.pad_token_id+1 , self.tokenizer.pad_token_id+1 + 32768))+\
            # [self.boi_token_id,self.eoi_token_id,self.img_token_id,self.eof_token_id]+\
            # [16, 9, 15,17, 20]
            allowed_image_token_ids = list(range(151854 , 184622))+\
            [self.img_token_id,self.eof_token_id]+\
            [9, 15, 16,17,18,19 ,20]

            # action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            mask_schedule = get_mask_chedule("cosine")
            # mask_schedule = get_mask_chedule("linear")
            temperature=1
            seq_len=self.max_new_tokens
            uncond_input_ids = None
            mask_token_id=151848
            top_k=None
            input_ids_gen = make_mask(history[0]['input_ids'], mask_token_id,mask_begin=151852,mask_end=151853,new_action_len=self.max_action_len).to(self.device)
            # print("input_ids.shape:",final_inputs['input_ids'].shape)
            # print("input_ids_gen.shape:",input_ids_gen.shape)
            input_ids=final_inputs['input_ids'].to(self.device)
            # print("input_ids:",input_ids)
            input_ids=torch.cat([input_ids,input_ids_gen],dim=1).to(self.device)
            # print("input_ids.shape:",input_ids.shape)
            # print("input_ids_gen:",input_ids_gen)

            generator = torch.Generator(device=self.device).manual_seed(42)

            noise_schedule = mask_schedule
            
            with torch.no_grad():
            
                    # print("not use vllm")
                    # print("final_inputs.input_ids:", final_inputs.input_ids)
                    # print("final_inputs.attention_mask:", final_inputs.attention_mask)
                    #记录时间 
                start = time.perf_counter()
                total_steps=self.steps
                # eoa_index=None
                for step in range(total_steps):
                    ratio = 1.0 * (step + 1) / total_steps # 从0到1 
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
                        self.max_action_len,
                        self.action_decay_rate,
                        )
                    # score_all.append(mean_all)
                outputs = sampled_ids#
                # print("outputs:",outputs)
        
                end = time.perf_counter()
                elapsed = end - start
                # print("converge_step:", outputs["converge_step"])

                # outputs = outputs["output_token_ids"]#
                    # print("outputs.shape:", outputs.shape)
                speed = (outputs.shape[-1])/elapsed
                print("speed:", speed)#token/s
                self.inference_time.append(speed)
  
           
            # if self.debug_image:
            #     img_index=torch.where(outputs==torch.tensor(self.img_token_id,dtype=outputs.dtype))
            #     eof_index=torch.where(outputs==torch.tensor(self.eof_token_id,dtype=outputs.dtype))
            #     image_1=outputs[:,img_index[1][0]+1:eof_index[1][0]]-self.bov_token_id
            #     # image_2=outputs[:,img_index[1][1]+1:eof_index[1][1]]-self.bov_token_id
            #     # print("image_1:",image_1)
            #     # print("image_2:",image_2)
            #     image_1=image_1.view(-1, 25,25)
            #     recon = self.image_tokenizer.decode(image_1)
            #     # image_2_text = self.image_tokenizer.decode(image_2)
            #     # recon = recon.view(-1, 25,25)
            #     recon_images = self.image_processor.postprocess(recon)["pixel_values"]
            #     for idx, im in enumerate(recon_images):
            #         im.save(f"./log/image_dis/image_dis_{self.count:03d}.jpg")
            #         self.count+=1
  
            boa_index=torch.where(outputs==torch.tensor(self.boa_token_id,dtype=outputs.dtype))#"boa_token_id": 151844,
            eoa_index=torch.where(outputs==torch.tensor(self.eoa_token_id,dtype=outputs.dtype))#"eoa_token_id": 151845,
            # print("boa_index:", boa_index)
            # print("eoa_index:", eoa_index)
            # print("outputs:", outputs)
            # print("outputs.shape:", outputs.shape)
            if len(eoa_index[1])>0:
                # print("boa_index:",boa_index)
                orig_outputs=outputs.clone()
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
            
            # if outputs.shape[-1] > 70:
            #     print("outputs:", outputs)
            # print("outputs:", outputs)
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )#[1,10,7]
            action = action_outputs[0]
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

          # unnormalize action
        if self.use_norm_single:
            action = self.unormalize_action_libero10(action)
        else:
            action = self.unormalize_action(action)

        # NOTE(zbzhu): Flip the gripper action here
        # refer to https://github.com/openvla/openvla/blob/1b024f242eda833dc8e321953f25cfd5f3d2f76d/experiments/robot/libero/run_libero_eval.py#L225
        action[..., -1] = np.where(action[..., -1] > 0, 1, -1)
        # print("action:",action)
        
        if self.use_one_step:
            # only one step
            action_pred = action[0:1]
        else:
            # action chunk
            action_pred = action
        # 绘制score_all
        # if self.debug_score:
        #     # score_all=score_all.detach().cpu().numpy()
        #     score_all = torch.stack(score_all).detach().cpu().numpy()
        #     # print("score_all.shape:",score_all.shape)
        #     plt.plot(score_all)
        #     # plt.savefig(f"./log/score/score_all_{self.count:03d}.png")
        #     plt.savefig(f"./log/score/score_all.png")
        #     self.count+=1
        #     plt.close()
        if self.use_cot:
            return action_pred, thought
        else:
            return action_pred
    
    def unormalize_action_libero10(self, action):

        ##libero10
        # logger.info("use libero10 norm")
        action_high = np.array([
            0.7713750600814819,
            0.8463749885559082,
            0.9371249675750732,
            0.13917870819568634,
            0.15953123569488525,
            0.32450997829437256,
            0.9995999336242676
        ])
        action_low = np.array([
            -0.6348749995231628,
            -0.7743749618530273,
            -0.7634999752044678,
            -0.09760086238384247,
            -0.14903677999973297,
            -0.2743905186653137,
            -1.0
        ])
        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action
    def unormalize_action(self, action):
        ##libero all
        action_high = np.array([
            0.93712500009996,
            0.86775000009256,
            0.93712500009996,
            0.13175314309916836,
            0.19275000005139997,
            0.3353504997073735,
            0.9996000000999599
        ])
        action_low = np.array([
            -0.7046250000751599,
            -0.80100000008544,
            -0.9375000001,
            -0.11467779149968735,
            -0.16395000004372,
            -0.2240490058320433,
            -1.0000000001
        ])

        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action
    
    
    
def mask_by_random_topk(mask_len, probs, temperature=1.0, generator=None):
    confidence = log(probs) + temperature * gumbel_noise(probs, generator=generator)
    sorted_confidence = torch.sort(confidence, dim=-1).values
    # print("sorted_confidence[,-10:]:",sorted_confidence[:,-10:])
    cut_off = torch.gather(sorted_confidence, 1, mask_len.long())
    masking = confidence < cut_off
    return masking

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
    max_action_len=70,
    action_decay_rate=None,

    ):

    eoa_index=None
    eoa_index_tuple=torch.where(input_ids_gen==151845)
    if len(eoa_index_tuple[1])>0:
        # input_ids_gen[:,eoa_index_tuple[1][0]+1:]=mask_token_id
        eoa_index=eoa_index_tuple[1][0]
        # print("-seq_len+eoa_index+1:",-seq_len+eoa_index+1)
        input_ids[:,-seq_len+eoa_index+1:]=mask_token_id
        

    logits = forward(model, input_ids, attention_mask=attention_mask)
    logits = logits[:, -(seq_len + 1):-1, :]
    logits = logits.float()
    # print("logits.shape:", logits.shape)
    if allowed_action_token_ids is not None:
        mask = torch.full_like(logits[:,-max_action_len:,:], float('-inf'))
        allowed_action_token_ids_tensor = torch.tensor(allowed_action_token_ids, device=logits.device)  # (vocab_size, )
        mask[:,:,allowed_action_token_ids_tensor]=0
        logits[:,-max_action_len:,:] += mask
    if allowed_image_token_ids is not None:
        mask = torch.full_like(logits[:,:-max_action_len,:], float('-inf'))
        allowed_image_token_ids_tensor = torch.tensor(allowed_image_token_ids, device=logits.device)  # (vocab_size, )
        mask[:,:,allowed_image_token_ids_tensor]=0
        logits[:,:-max_action_len,:] += mask
    probs = logits.softmax(dim=-1) # 只允许采样图像和动作区域
    sampled = probs.reshape(-1, logits.size(-1))#(b*seq,vocabsize)
    top_k=None
    if top_k is not None:
        topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)#[B*T, k]
        topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
        sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]#[B*seq_len] 内部下标
        sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])#[B, T]

    else:
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])#挑选每个位置概率最大的下标

    unknown_map = input_ids_gen == mask_token_id
    # if action_decay_rate and ratio<action_decay_rate:
        # print(f"ratio:{ratio} action_decay_rate:{action_decay_rate}")
        # unknown_map[:,-max_action_len:]=False

    # print("eoa_index:",eoa_index)
    # if eoa_index is not None:
    #     # print("unknown_map.shape:",unknown_map.shape)
    #     # print("before unknown_map:",unknown_map)
    #     unknown_map[:,eoa_index+1:]=False
    #     # print("after unknown_map:",unknown_map)
    # print("eoa_index:",eoa_index)
    # print(f"ration:{ratio*72} unknown_map:{unknown_map[:,-70:]}")
    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])#[B, T, 1]#提取预测下标对应的概率
    selected_probs = selected_probs.squeeze(-1)#[B, T]#去掉最后一维
    # score = selected_probs[unknown_map].sort().values[-10:]
    # print("score:",score)
    # num = unknown_map.sum()
    # print("num:",num)
    # mean_all = (selected_probs * unknown_map).sum() / num.clamp_min(1)
    # print("mean_all:",mean_all)

    selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)
    unknown_map = input_ids_gen == mask_token_id
    if action_decay_rate and ratio<action_decay_rate:
        # print(f"ratio:{ratio} action_decay_rate:{action_decay_rate}")
        selected_probs[:,-max_action_len+1:]=-100#抑制动作生成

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
        logits = forward(model, input_ids, attention_mask=attention_mask)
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
            return build_blockwise_attn_mask(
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
            print(f'[kv-cache] falling back to causal prefix mask: {exc}', flush=True)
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
            print(f'[kv-cache] falling back to causal prefix mask: {exc}', flush=True)
            return _causal_attention_bias(input_ids, dtype)
    return torch.ones_like(input_ids)


def _cached_suffix_attention_mask(model, cached_prefix_input_ids, cached_input_ids):
    full_input_ids = torch.cat([cached_prefix_input_ids, cached_input_ids], dim=1)
    query_start = cached_prefix_input_ids.shape[1]
    base_model = getattr(model, 'model', None)
    dtype = model.dtype
    if base_model is not None and getattr(base_model, 'use_blockwise_attn_mask', False):
        try:
            mask = _build_blockwise_attn_mask_v4(
                full_input_ids,
                boi_token_id=151852,
                boa_token_id=151844,
                pad_token_id=151643,
                return_bool_mask=False,
                past_key_values_length=0,
                allow_missing_boa=True,
            )
        except Exception as exc:
            print(f'[kv-cache] falling back to legacy blockwise suffix mask: {exc}', flush=True)
            mask = build_blockwise_attn_mask(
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
        print(f'[kv-cache] disabled for this step: {type(exc).__name__}: {exc}', flush=True)
        return None
    return {
        'past_key_values': outputs['past_key_values'],
        'cached_prefix_input_ids': cached_prefix_input_ids,
        'bridge_input_ids': bridge_input_ids,
    }

def prepare_denoise_kv_cache_full(model, prefix_input_ids):
    """Cache the FULL prefix (no held-out "bridge" token).

    The observation image is a single bidirectional block under the model's
    training-time mask (build_blockwise_attn_mask_v3), and that block spans the
    entire prefix -- including its last token. Holding that token out of the
    cache (as prepare_denoise_kv_cache does) means the cached observation K/V are
    computed without attending to it, so they diverge from the non-KV-cache
    baseline. Caching the full prefix keeps the block intact; the logit that
    predicts the first generated token is read off the last prefix position
    (prefix_next_logits), mirroring prepare_action_denoise_kv_cache.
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
        print(f'[kv-cache] disabled for this step: {type(exc).__name__}: {exc}', flush=True)
        return None
    return {
        'past_key_values': outputs['past_key_values'],
        'cached_prefix_input_ids': prefix_input_ids,
        'prefix_next_logits': outputs['logits'][:, -1:, :].detach(),
    }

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
        print(f'[kv-cache] action cache disabled for this step: {type(exc).__name__}: {exc}', flush=True)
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
    mask_action=torch.full((1, new_action_len-1),mask_token_id) # action长度为什么是70？ 
    mask_inputs=torch.cat([mask_inputs,mask_action],dim=1)
    # print("mask_inputs:",mask_inputs)
    return mask_inputs

class EmuVLAModel_i_ia_dis_2stage(EmuVLAModel):
    def __init__(self,emu_hub,vq_hub,vision_hub,device,window_size=1,fast_path="/data/user/wsong890/user68/project/UniVLA/pretrain/fast",**kwargs):
        super().__init__(emu_hub,vq_hub,vision_hub,device,fast_path)
        self.window_size=window_size
        
        torch.set_printoptions(threshold=2000)
        self.vision_queue = Queue(maxsize=self.window_size)  
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)
        # self.use_mutil_maxnewtokens=use_mutil_maxnewtokens
        self.max_new_tokens=kwargs.get("max_new_tokens",747+70)
        self.predict_action_frames=kwargs.get("action_chunk",10)
        self.steps=kwargs.get("denoise_steps",72)
        self.inference_time=[]
        self.debug_image=kwargs.get("debug_image",False)
        self.debug_score=kwargs.get("debug_score",False)
        # self.debug_score=True
        # self.debug_image=True
        self.count=0
        self.use_norm_single=kwargs.get("use_norm_single",False)
        self.max_action_len=kwargs.get("max_action_len",70)
        self.img_size=kwargs.get("img_size",(200,200))
        self.wrist_img_size=kwargs.get("wrist_img_size",(80,80))
        self.action_steps=kwargs.get("action_steps",24)
        self.image_steps=kwargs.get("image_steps",64)
        self.use_kv_cache=kwargs.get("use_kv_cache",True)
        self.kv_cache_hits=0
        self.kv_cache_misses=0
        self.kv_cache_prefix_tokens=0
        self.kv_cache_suffix_tokens=0
        self.action_kv_cache_hits=0
        self.action_kv_cache_misses=0
        self.action_kv_cache_prefix_tokens=0
        self.action_kv_cache_suffix_tokens=0
        logger.info(f"self.window_size:{self.window_size}")
        logger.info(f"self.predict_action_frames:{self.predict_action_frames}")
        logger.info(f"self.max_new_tokens:{self.max_new_tokens}")
        logger.info(f"self.steps:{self.steps}")
        logger.info(f"use video_mode:{self.video_mode}")
        logger.info(f"use_norm_single:{self.use_norm_single}")
        logger.info(f"max_action_len:{self.max_action_len}")
        logger.info(f"img_size:{self.img_size}")
        logger.info(f"wrist_img_size:{self.wrist_img_size}")
        logger.info(f"fast_path:{self.fast_path}")
        logger.info(f"action_steps:{self.action_steps}")
        logger.info(f"image_steps:{self.image_steps}")
        logger.info(f"use_kv_cache:{self.use_kv_cache}")
    def step(self, image, goal):
        """Step function."""
        score_all=[]
        # preprocess observation
        image_code, gripper_code = self.preprocess(image,self.img_size,self.wrist_img_size)
        
        prompt,neg_prompt = goal,""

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
        
        if self.video_mode:
            # print("use video_mode")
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
            allowed_image_token_ids = list(range(151854 , 184622))+\
            [self.img_token_id,self.eof_token_id]+\
            [9, 15, 16,17, 20]

            # action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            mask_schedule = get_mask_chedule("cosine")
            # mask_schedule = get_mask_chedule("linear")
            temperature=1
            # seq_len=self.max_new_tokens
            uncond_input_ids = None
            mask_token_id=151848
            top_k=None
            prefix_input_ids=final_inputs['input_ids'].to(self.device)



            generator = torch.Generator(device=self.device).manual_seed(42)

            noise_schedule = mask_schedule
            
            with torch.no_grad():
                kv_cache = prepare_denoise_kv_cache(self.model, prefix_input_ids) if self.use_kv_cache else None
                if kv_cache is not None:
                    self.kv_cache_hits += 1
                    self.kv_cache_prefix_tokens += kv_cache['cached_prefix_input_ids'].shape[1]
                elif self.use_kv_cache:
                    self.kv_cache_misses += 1

                input_ids_gen = make_mask_image(history[0]['input_ids'], mask_token_id,mask_begin=151852,mask_end=151853).to(self.device)
                if kv_cache is not None:
                    input_ids=torch.cat([kv_cache['bridge_input_ids'],input_ids_gen],dim=1).to(self.device)
                    kv_attention_mask = _cached_suffix_attention_mask(self.model, kv_cache['cached_prefix_input_ids'], input_ids)
                else:
                    input_ids=torch.cat([prefix_input_ids,input_ids_gen],dim=1).to(self.device)
                    kv_attention_mask = None
                start = time.perf_counter()
                iamge_steps=self.image_steps
                seq_len=747
                # eoa_index=None
                for step in range(iamge_steps):
                    ratio = 1.0 * (step + 1) / iamge_steps
                    input_ids, input_ids_gen, temperature, sampled_ids = denoise_image(
                        self.model, 
                        input_ids, 
                        input_ids_gen,
                        None, 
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
                input_ids[:,-seq_len:] = sampled_ids#
                image_suffix_input_ids = input_ids
                # print("sampled_ids:",sampled_ids)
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

                if action_kv_cache is not None:
                    input_ids=input_ids_gen.clone().to(self.device)
                    kv_attention_mask = _cached_suffix_attention_mask(self.model, action_kv_cache['cached_prefix_input_ids'], input_ids)
                    self.action_kv_cache_suffix_tokens += input_ids.shape[1]
                else:
                    input_ids=torch.cat([image_suffix_input_ids,input_ids_gen],dim=1).to(self.device)
                    if kv_cache is not None:
                        kv_attention_mask = _cached_suffix_attention_mask(self.model, kv_cache['cached_prefix_input_ids'], input_ids)
                        self.kv_cache_suffix_tokens += input_ids.shape[1]
                    else:
                        kv_attention_mask = None
                action_steps=self.action_steps
                seq_len=70
                for step in range(action_steps):
                    ratio = 1.0 * (step + 1) / action_steps
                    noise_schedule = mask_schedule
                    input_ids, input_ids_gen, temperature, sampled_ids = denoise_action(
                        self.model, 
                        input_ids, 
                        input_ids_gen,
                        None, 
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
  
  
            boa_index=torch.where(outputs==torch.tensor(self.boa_token_id,dtype=outputs.dtype))#"boa_token_id": 151844,
            eoa_index=torch.where(outputs==torch.tensor(self.eoa_token_id,dtype=outputs.dtype))#"eoa_token_id": 151845,

            if len(eoa_index[1])>0:
                # print("boa_index:",boa_index)
                orig_outputs=outputs.clone()
                outputs=outputs[:,boa_index[1][0]+1:eoa_index[1][0]]
                
                orig_outputs=orig_outputs[:,boa_index[1][0]+1:eoa_index[1][0]+1]#保留 eoa 去掉boa，因为图像token结束自带一个boa
            else:
                print("find no eoa")
                outputs=outputs[:,boa_index[1][0]+1:]
     
                orig_outputs = torch.cat([outputs, torch.tensor(self.eoa_token_id,dtype=outputs.dtype,device=outputs.device).view(1,1)], dim=1)
   
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )#[1,10,7]
            action = action_outputs[0]
  
            if self.video_mode:
                self.add_action(orig_outputs.detach().cpu())

          # unnormalize action
        if self.use_norm_single:
            action = self.unormalize_action_libero10(action)
        else:
            action = self.unormalize_action(action)

        # NOTE(zbzhu): Flip the gripper action here
        # refer to https://github.com/openvla/openvla/blob/1b024f242eda833dc8e321953f25cfd5f3d2f76d/experiments/robot/libero/run_libero_eval.py#L225
        action[..., -1] = np.where(action[..., -1] > 0, 1, -1)
        # print("action:",action)
        
        if self.use_one_step:
            # only one step
            action_pred = action[0:1]
        else:
            # action chunk
            action_pred = action
 
        if self.use_cot:
            return action_pred, thought
        else:
            return action_pred
    
    def unormalize_action_libero10(self, action):

        ##libero10
        # logger.info("use libero10 norm")
        action_high = np.array([
            0.7713750600814819,
            0.8463749885559082,
            0.9371249675750732,
            0.13917870819568634,
            0.15953123569488525,
            0.32450997829437256,
            0.9995999336242676
        ])
        action_low = np.array([
            -0.6348749995231628,
            -0.7743749618530273,
            -0.7634999752044678,
            -0.09760086238384247,
            -0.14903677999973297,
            -0.2743905186653137,
            -1.0
        ])
        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action
    def unormalize_action(self, action):
        ##libero all
        action_high = np.array([
            0.93712500009996,
            0.86775000009256,
            0.93712500009996,
            0.13175314309916836,
            0.19275000005139997,
            0.3353504997073735,
            0.9996000000999599
        ])
        action_low = np.array([
            -0.7046250000751599,
            -0.80100000008544,
            -0.9375000001,
            -0.11467779149968735,
            -0.16395000004372,
            -0.2240490058320433,
            -1.0000000001
        ])

        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action


def _sample_logits_in_chunks(logits, generator=None, chunk_size=64):
    sampled_chunks = []
    selected_prob_chunks = []
    vocab_size = logits.size(-1)
    for start in range(0, logits.size(1), chunk_size):
        end = min(start + chunk_size, logits.size(1))
        probs = logits[:, start:end, :].float().softmax(dim=-1)
        sampled = torch.multinomial(
            probs.reshape(-1, vocab_size),
            1,
            generator=generator,
        )[:, 0].view(logits.size(0), end - start)
        selected_probs = torch.gather(probs, -1, sampled.long()[..., None]).squeeze(-1)
        sampled_chunks.append(sampled)
        selected_prob_chunks.append(selected_probs)
        del probs
    return torch.cat(sampled_chunks, dim=1), torch.cat(selected_prob_chunks, dim=1)

def _sample_logits_reference(logits, generator=None, argmax_from=None):
    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))
    sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])
    if argmax_from is not None:
        # Greedy decode from this position on. The multinomial above still
        # runs over the full sequence so the RNG stream (and therefore the
        # sampling of every position before argmax_from) is bit-identical to
        # a run without argmax.
        sampled_ids[:, argmax_from:] = probs[:, argmax_from:, :].argmax(dim=-1)
    return sampled_ids, probs

def _restrict_logits_to_allowed_ids_(logits, allowed_token_ids):
    allowed_token_ids = torch.as_tensor(allowed_token_ids, dtype=torch.long, device=logits.device)
    allowed_logits = logits.index_select(2, allowed_token_ids).clone()
    logits.fill_(-float("inf"))
    logits.index_copy_(2, allowed_token_ids, allowed_logits)
    return logits

def _prepend_prefix_logit_(logits, prefix_logit, out_len, chunk=64):
    """In-place, bounded-memory equivalent of
    ``torch.cat([prefix_logit, logits[:, :out_len - 1, :]], dim=1)``.

    The per-step logits tensor is large (``[1, ~817, vocab]`` float32 ~= 576 MiB).
    ``torch.cat`` allocates a second full-size copy, doubling the transient peak
    and pushing a nearly-full 24 GiB GPU into OOM. This shifts the existing
    tensor down by one row (dropping the last row) and writes ``prefix_logit``
    into row 0, using at most ``chunk`` rows of scratch memory instead of a full
    duplicate. Result is bit-identical to the cat.
    """
    prefix_logit = prefix_logit.to(device=logits.device, dtype=logits.dtype)
    j = out_len
    while j > 1:
        lo = max(1, j - chunk)
        logits[:, lo:j, :] = logits[:, lo - 1:j - 1, :].clone()
        j = lo
    logits[:, :1, :] = prefix_logit
    return logits[:, :out_len, :]

class DenoiseScheduler:
    def __init__(self, mode='baseline', image_len=747, action_len=70, image_cap_ratio=0.5):
        self.mode = mode
        self.image_len = image_len
        self.action_len = action_len
        self.image_cap_ratio = image_cap_ratio

    def apply_image_cap(self, masking, unknown_map, input_ids_gen, image_len, mask_token_id):
        already_revealed = (input_ids_gen[:, :image_len] != mask_token_id).sum(dim=-1)
        max_reveal = int(self.image_len * self.image_cap_ratio)
        for b in range(already_revealed.shape[0]):
            if already_revealed[b].item() >= max_reveal:
                masking[b, :image_len] = masking[b, :image_len] | unknown_map[b, :image_len]

    def step(self, masking, unknown_map, input_ids_gen, image_len, mask_token_id):
        if self.mode == 'image_cap':
            self.apply_image_cap(masking, unknown_map, input_ids_gen, image_len, mask_token_id)


def _mask_schedule_alpha(noise_schedule, progress):
    """Convert an existing remaining-mask schedule to ReMDM's alpha."""
    progress = float(progress)
    if progress <= 0.0:
        return 0.0
    if progress >= 1.0:
        return 1.0
    mask_ratio = noise_schedule(torch.tensor(progress, dtype=torch.float32))
    return float((1.0 - mask_ratio).clamp(min=0.0, max=1.0).item())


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


def _denoise_phase2_shared_image(
    model,
    input_ids,
    input_ids_gen,
    generator,
    ratio,
    mask_token_id,
    noise_schedule,
    seq_len,
    temperature,
    allowed_action_token_ids,
    allowed_image_token_ids,
    phase2_step,
    phase2_total,
    scheduler,
    past_key_values,
    cached_prefix_input_ids,
    kv_attention_mask,
    prefix_next_logits,
    action_noise_schedule,
    remdm_strategy,
    remdm_temperature,
    remdm_temperature_end,
    remdm_temperature_anneal,
    remdm_loop_k,
    remdm_loop_tail_freeze,
    remdm_loop_start_step,
    remdm_stats,
    smc_stats,
    smc_action_temperature,
    action_argmax,
):
    """Phase-2 step with one shared image trajectory and per-particle actions.

    Valid because the blockwise mask gives image queries no action keys
    (information flows image -> action only), so the image denoise is
    action-independent: pass 1 runs it once at batch 1 and extends the prefix
    KV with the image rows; pass 2 denoises only the [BOA + action] rows per
    particle against broadcast views of that extended cache.  Callers must
    keep the image part of every particle row identical (guaranteed by the
    fork and by this function broadcasting the shared reveal).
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

    sampled_image_ids, image_probs = _sample_logits_reference(
        image_logits, generator=generator
    )
    image_gen = input_ids_gen[:1, :image_len]
    image_unknown = image_gen == mask_token_id
    sampled_image_ids = torch.where(image_unknown, sampled_image_ids, image_gen)
    image_sel = torch.gather(
        image_probs, -1, sampled_image_ids.long()[..., None]
    ).squeeze(-1)
    image_sel = torch.where(
        image_unknown, image_sel, torch.finfo(image_sel.dtype).max
    )

    temperature = temperature * (1.0 - ratio)
    mask_ratio = noise_schedule(torch.tensor(ratio))
    image_mask_len = (image_len * mask_ratio).floor().unsqueeze(0).to(image_logits.device)
    image_mask_len = torch.clamp(
        image_mask_len,
        min=torch.zeros_like(image_mask_len),
        max=image_unknown.sum(dim=-1, keepdim=True),
    )
    image_masking = mask_by_random_topk(
        image_mask_len, image_sel, temperature, generator=generator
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
    if remdm_strategy != 'none' and step_remdm_temperature != 1.0:
        action_logits.div_(step_remdm_temperature)
    if smc_stats is not None and smc_action_temperature != 1.0:
        action_logits.div_(smc_action_temperature)

    sampled_act, act_probs = _sample_logits_reference(
        action_logits,
        generator=generator,
        argmax_from=0 if action_argmax else None,
    )
    act_gen = input_ids_gen[:, image_len + 1:]
    act_unknown = act_gen == mask_token_id
    sampled_act = torch.where(act_unknown, sampled_act, act_gen)
    clean_act_probs = torch.gather(
        act_probs, -1, sampled_act.long()[..., None]
    ).squeeze(-1)
    act_sel = torch.where(
        act_unknown, clean_act_probs, torch.finfo(clean_act_probs.dtype).max
    )

    action_phase_ratio = (
        (phase2_step + 1) / phase2_total if phase2_total and phase2_total > 0 else 1.0
    )
    action_schedule = (
        action_noise_schedule if action_noise_schedule is not None else noise_schedule
    )
    action_mask_ratio = action_schedule(torch.tensor(action_phase_ratio))
    # 70-token logical span to match the joint path's schedule arithmetic.
    action_mask_len = (70 * action_mask_ratio).floor().unsqueeze(0).to(action_logits.device)
    action_mask_len = torch.clamp(
        action_mask_len,
        min=torch.zeros_like(action_mask_len),
        max=act_unknown.sum(dim=-1, keepdim=True),
    )
    action_mask_len = torch.clamp(action_mask_len, max=68)
    action_masking = mask_by_random_topk(
        action_mask_len, act_sel, temperature, generator=generator
    )

    if remdm_strategy == 'loop':
        in_loop_window = (
            phase2_step is not None
            and phase2_total
            and remdm_loop_start_step <= phase2_step
            and phase2_step < phase2_total - remdm_loop_tail_freeze
        )
        if in_loop_window:
            loop_remask = loop_remask_positions(
                act_gen,
                clean_act_probs,
                mask_token_id=mask_token_id,
                eoa_token_id=151845,
                k=remdm_loop_k,
            )
            action_masking = action_masking | loop_remask
            if remdm_stats is not None:
                remdm_stats['remasked'] = (
                    remdm_stats.get('remasked', 0) + loop_remask.sum()
                )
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
    if scheduler is not None:
        unknown_map = input_ids_gen == mask_token_id
        scheduler.step(masking, unknown_map, input_ids_gen, image_len, mask_token_id)
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)
    input_ids[:, -seq_len:] = input_ids_gen
    return input_ids, input_ids_gen, temperature, sampled_ids


def denoise_2phase_decoupled_capped(
    model,
    input_ids,
    input_ids_gen,
    attention_mask,
    generator,
    ratio,
    mask_token_id,
    noise_schedule,
    seq_len=747 + 70,
    temperature=1,
    allowed_action_token_ids=None,
    allowed_image_token_ids=None,
    image_only=False,
    step_info=None,
    phase2_step=None,
    phase2_total=None,
    scheduler=None,
    past_key_values=None,
    cached_prefix_input_ids=None,
    kv_attention_mask=None,
    prefix_next_logits=None,
    remove_action_tail=True,
    action_noise_schedule=None,
    remdm_strategy='none',
    remdm_eta=0.05,
    remdm_temperature=1.0,
    remdm_temperature_end=None,
    remdm_temperature_anneal='step',
    remdm_confidence=None,
    remdm_stats=None,
    remdm_loop_k=2,
    remdm_loop_tail_freeze=3,
    remdm_loop_start_step=0,
    smc_stats=None,
    smc_action_temperature=1.0,
    smc_shared_image=False,
    action_argmax=False,
):
    use_kv_cache = past_key_values is not None and cached_prefix_input_ids is not None
    image_len = seq_len - 70
    action_len = 70
    remdm_action_ids = None
    # Per-row EOA scan so batched SMC particles never mask each other's tails
    # (single-row behavior is unchanged).
    eoa_rows, eoa_cols = torch.where(input_ids_gen == 151845)
    if eoa_rows.numel() > 0:
        for row in torch.unique(eoa_rows):
            row_eoa_index = eoa_cols[eoa_rows == row][0]
            if use_kv_cache:
                input_ids[row, row_eoa_index + 1:] = mask_token_id
            else:
                input_ids[row, -seq_len + row_eoa_index + 1:] = mask_token_id

    if image_only:
        if use_kv_cache:
            # Full prefix is cached; the suffix is just the generated region.
            # Optionally keep only the generated image tokens + BOA boundary.
            image_input_ids = input_ids[:, :image_len + 1] if remove_action_tail else input_ids
            image_attention_mask = _cached_suffix_attention_mask(
                model,
                cached_prefix_input_ids,
                image_input_ids,
            )
            logits = forward(
                model,
                image_input_ids,
                attention_mask=image_attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            # gen[0] logit comes from the last prefix position (prefix_next_logits);
            # gen[1:] come from the suffix positions gen[0..image_len-2].
            if prefix_next_logits is None:
                prefix_logit = torch.zeros_like(logits[:, :1, :])
            else:
                prefix_logit = prefix_next_logits.to(device=logits.device, dtype=logits.dtype)
            logits = torch.cat([prefix_logit, logits[:, :image_len - 1, :]], dim=1)
            #logits = _prepend_prefix_logit_(logits, prefix_logit, image_len)
        else:
            image_input_ids = input_ids[:, :-(action_len - 1)] if remove_action_tail else input_ids
            logits = forward(model, image_input_ids, attention_mask=attention_mask)
            if remove_action_tail:
                logits = logits[:, -(image_len + 2):-2, :]
            else:
                # Align the full-sequence logits to the generated region, then
                # retain only the image-token predictions for this phase.
                logits = logits[:, -(seq_len + 1):-1, :][:, :image_len, :]

        if allowed_image_token_ids is not None:
            _restrict_logits_to_allowed_ids_(logits, allowed_image_token_ids)

        #sampled_image_ids, selected_probs = _sample_logits_in_chunks(logits, generator=generator)
        sampled_image_ids, probs = _sample_logits_reference(logits, generator=generator)
        unknown_map = input_ids_gen == mask_token_id
        image_unknown_map = unknown_map[:, :image_len]
        sampled_image_ids = torch.where(
            image_unknown_map,
            sampled_image_ids,
            input_ids_gen[:, :image_len],
        )
        sampled_ids = input_ids_gen.clone()
        sampled_ids[:, :image_len] = sampled_image_ids
        sampled_ids[:, image_len + 1:] = mask_token_id

        mask_ratio = noise_schedule(torch.tensor(ratio))
        selected_probs = torch.gather(probs, -1, sampled_image_ids.long()[..., None]).squeeze(-1)
        selected_probs = torch.where(
            image_unknown_map,
            selected_probs,
            torch.finfo(selected_probs.dtype).max,
        )

        temperature = temperature * (1.0 - ratio)
        mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)
        action_unknown_num = unknown_map[:, image_len + 1:].sum(dim=-1, keepdim=True)
        image_mask_len = mask_len - action_unknown_num
        image_unknown_num = image_unknown_map.sum(dim=-1, keepdim=True)
        image_mask_len = torch.clamp(image_mask_len, min=torch.zeros_like(image_mask_len), max=image_unknown_num)
        image_masking = mask_by_random_topk(image_mask_len, selected_probs, temperature, generator=generator)
        boa_keep = torch.zeros(unknown_map[:, image_len:image_len + 1].shape, dtype=torch.bool, device=unknown_map.device)
        action_masking = torch.ones_like(unknown_map[:, image_len + 1:], dtype=torch.bool)
    else:
        if (
            smc_shared_image
            and use_kv_cache
            and input_ids.shape[0] > 1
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
                temperature,
                allowed_action_token_ids,
                allowed_image_token_ids,
                phase2_step,
                phase2_total,
                scheduler,
                past_key_values,
                cached_prefix_input_ids,
                kv_attention_mask,
                prefix_next_logits,
                action_noise_schedule,
                remdm_strategy,
                remdm_temperature,
                remdm_temperature_end,
                remdm_temperature_anneal,
                remdm_loop_k,
                remdm_loop_tail_freeze,
                remdm_loop_start_step,
                remdm_stats,
                smc_stats,
                smc_action_temperature,
                action_argmax,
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
            # gen[0] logit comes from the last prefix position (prefix_next_logits);
            # the rest come from the suffix positions.
            if prefix_next_logits is None:
                prefix_logit = torch.zeros_like(logits[:, :1, :])
            else:
                prefix_logit = prefix_next_logits.to(device=logits.device, dtype=logits.dtype)
            logits = torch.cat([prefix_logit, logits[:, :seq_len - 1, :]], dim=1)
            #logits = _prepend_prefix_logit_(logits, prefix_logit, seq_len)
        else:
            logits = forward(model, input_ids, attention_mask=attention_mask)
            logits = logits[:, -(seq_len + 1):-1, :]

        if allowed_action_token_ids is not None:
            _restrict_logits_to_allowed_ids_(logits[:, -70:, :], allowed_action_token_ids)
        if allowed_image_token_ids is not None:
            _restrict_logits_to_allowed_ids_(logits[:, :-70, :], allowed_image_token_ids)

        # ReMDM temperature scaling is action-only; image sampling remains
        # identical to the original two-phase MaskGIT path.
        step_remdm_temperature = _remdm_step_temperature(
            remdm_temperature,
            remdm_temperature_end,
            remdm_temperature_anneal,
            phase2_step,
            phase2_total,
            remdm_loop_tail_freeze,
        )
        if remdm_strategy != 'none' and step_remdm_temperature != 1.0:
            logits[:, image_len + 1:, :].div_(step_remdm_temperature)
        # SMC action tempering is likewise action-only and independent of the
        # ReMDM flag, so SMC-only runs can still control sampling sharpness.
        if smc_stats is not None and smc_action_temperature != 1.0:
            logits[:, image_len + 1:, :].div_(smc_action_temperature)

        #sampled_ids, selected_probs = _sample_logits_in_chunks(logits, generator=generator)
        sampled_ids, probs = _sample_logits_reference(
            logits,
            generator=generator,
            argmax_from=(image_len + 1) if action_argmax else None,
        )

        unknown_map = input_ids_gen == mask_token_id
        sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

        mask_ratio = noise_schedule(torch.tensor(ratio))
        clean_candidate_probs = torch.gather(
            probs, -1, sampled_ids.long()[..., None]
        ).squeeze(-1)
        selected_probs = torch.where(
            unknown_map,
            clean_candidate_probs,
            torch.finfo(clean_candidate_probs.dtype).max,
        )

        temperature = temperature * (1.0 - ratio)
        image_mask_len = (image_len * mask_ratio).floor().unsqueeze(0).to(logits.device)
        action_phase_ratio = (phase2_step + 1) / phase2_total if phase2_total and phase2_total > 0 else 1.0
        action_schedule = action_noise_schedule if action_noise_schedule is not None else noise_schedule

        img_unknown = unknown_map[:, :image_len].sum(dim=-1, keepdim=True)
        image_mask_len = torch.clamp(image_mask_len, min=torch.zeros_like(image_mask_len), max=img_unknown)

        image_masking = mask_by_random_topk(image_mask_len, selected_probs[:, :image_len], temperature, generator=generator)
        boa_keep = torch.zeros(unknown_map[:, image_len:image_len + 1].shape, dtype=torch.bool, device=unknown_map.device)
        if remdm_strategy in ('none', 'loop'):
            action_mask_ratio = action_schedule(torch.tensor(action_phase_ratio))
            action_mask_len = (action_len * action_mask_ratio).floor().unsqueeze(0).to(logits.device)
            act_unknown = unknown_map[:, image_len + 1:].sum(dim=-1, keepdim=True)
            action_mask_len = torch.clamp(
                action_mask_len,
                min=torch.zeros_like(action_mask_len),
                max=act_unknown,
            )
            action_mask_len = torch.clamp(action_mask_len, max=68)
            action_masking = mask_by_random_topk(
                action_mask_len,
                selected_probs[:, image_len + 1:],
                temperature,
                generator=generator,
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
                    loop_remask = loop_remask_positions(
                        input_ids_gen[:, image_len + 1:],
                        clean_candidate_probs[:, image_len + 1:],
                        mask_token_id=mask_token_id,
                        eoa_token_id=151845,
                        k=remdm_loop_k,
                    )
                    action_masking = action_masking | loop_remask
                    if remdm_stats is not None:
                        remdm_stats['remasked'] = (
                            remdm_stats.get('remasked', 0) + loop_remask.sum()
                        )
                if remdm_stats is not None:
                    remdm_stats['unmasked'] = (
                        remdm_stats.get('unmasked', 0)
                        + (unknown_map[:, image_len + 1:] & ~action_masking).sum()
                    )
        else:
            if phase2_step is None or phase2_total is None or phase2_total <= 0:
                raise ValueError('ReMDM requires a non-empty phase-2 action schedule')
            action_alpha_t = _mask_schedule_alpha(
                action_schedule, phase2_step / phase2_total
            )
            action_alpha_s = _mask_schedule_alpha(
                action_schedule, (phase2_step + 1) / phase2_total
            )
            if not (
                math.isfinite(action_alpha_t)
                and math.isfinite(action_alpha_s)
            ):
                raise ValueError(
                    'The action mask schedule must produce finite values'
                )
            if action_alpha_s + 1e-7 < action_alpha_t:
                raise ValueError(
                    'The action mask schedule must monotonically reveal tokens'
                )
            remdm_output = remdm_step(
                input_ids_gen[:, image_len + 1:],
                sampled_ids[:, image_len + 1:],
                clean_candidate_probs[:, image_len + 1:],
                mask_token_id=mask_token_id,
                alpha_t=action_alpha_t,
                alpha_s=action_alpha_s,
                strategy=remdm_strategy,
                eta=remdm_eta,
                confidence=remdm_confidence,
                generator=generator,
                validate_tensor_values=False,
                synchronize_statistics=False,
            )
            remdm_action_ids = remdm_output.transition_ids
            sampled_ids[:, image_len + 1:] = remdm_output.clean_ids
            if remdm_confidence is not None:
                remdm_confidence.copy_(remdm_output.confidence)
            if remdm_stats is not None:
                remdm_stats['remasked'] = (
                    remdm_stats.get('remasked', 0) + remdm_output.num_remasked
                )
                remdm_stats['unmasked'] = (
                    remdm_stats.get('unmasked', 0) + remdm_output.num_unmasked
                )
            action_masking = remdm_action_ids.eq(mask_token_id)
        if smc_stats is not None:
            # SR-SMC incremental weight (paper Eq. 13): log confidence of the
            # action tokens committed this step, i.e. positions that were
            # masked and leave this step unmasked.  Positions beyond a row's
            # first committed EOA never reach the FAST decoder and the model
            # is usually very confident on that filler, so counting them
            # would bias resampling toward early-EOA particles; exclude them.
            act_committed = ~action_masking
            act_ids = sampled_ids[:, image_len + 1:]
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

    masking = torch.cat([image_masking, boa_keep, action_masking], dim=1)
    if scheduler is not None:
        scheduler.step(masking, unknown_map, input_ids_gen, image_len, mask_token_id)

    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)
    if remdm_action_ids is not None:
        input_ids_gen[:, image_len + 1:] = remdm_action_ids
    # With the full-prefix cache the suffix (input_ids) is exactly the generated
    # region, so the last seq_len tokens always correspond to input_ids_gen in
    # both the KV-cache and non-KV-cache paths.
    input_ids[:, -seq_len:] = input_ids_gen
    return input_ids, input_ids_gen, temperature, sampled_ids


class DllmFeatureCache:
    """Per-layer dLLM feature cache for either two-phase denoise stage.

    Refresh steps run the normal joint forward while hooks capture, for every
    decoder layer, the generated-region K (stored post-RoPE), V, attention output
    (post-o_proj) and MLP output. Cached steps recompute only a subset of rows
    (action rows + the image rows selected by V-verify) and reuse the cached
    features everywhere else.
    """

    def __init__(self, model, prefix_past_key_values, prefix_len, gen_len):
        base = model.model
        self.layers = base.layers
        self.num_layers = len(base.layers)
        # Legacy tuple: [(k, v), ...] with k, v of shape [B, n_kv, P, head_dim].
        self.prefix_kv = prefix_past_key_values
        self.prefix_len = prefix_len
        self.gen_len = gen_len
        self.k = [None] * self.num_layers      # [B, n_kv, G, hd], post-RoPE
        self.v = [None] * self.num_layers      # [B, G, n_kv*hd], pre-RoPE (V has no RoPE)
        self.attn = [None] * self.num_layers   # [B, G, H], post-o_proj
        self.mlp = [None] * self.num_layers    # [B, G, H]
        self._raw_k = [None] * self.num_layers
        self.ready = False

    def capture_refresh(self, run_forward):
        """Run one full denoise step while capturing generated-region features."""
        self.ready = False

        def save(store, idx):
            def hook(module, inputs, output):
                store[idx] = output[0] if isinstance(output, tuple) else output
            return hook

        handles = []
        for idx, layer in enumerate(self.layers):
            handles.append(layer.self_attn.k_proj.register_forward_hook(save(self._raw_k, idx)))
            handles.append(layer.self_attn.v_proj.register_forward_hook(save(self.v, idx)))
            handles.append(layer.self_attn.register_forward_hook(save(self.attn, idx)))
            handles.append(layer.mlp.register_forward_hook(save(self.mlp, idx)))
        try:
            result = run_forward()
        finally:
            for handle in handles:
                handle.remove()
        self._finalize()
        return result

    def _finalize(self):
        """Apply RoPE (at absolute suffix positions) to the captured raw K."""
        attn0 = self.layers[0].self_attn
        n_kv, head_dim = attn0.num_key_value_heads, attn0.head_dim
        total_len = self.prefix_len + self.gen_len
        pos_ids = None
        for idx in range(self.num_layers):
            raw = self._raw_k[idx]
            if raw is None or raw.shape[1] != self.gen_len:
                captured_len = None if raw is None else raw.shape[1]
                raise RuntimeError(
                    'dLLM refresh captured an unexpected suffix length: '
                    f'expected {self.gen_len}, got {captured_len}'
                )
            bsz = raw.shape[0]
            k = raw.view(bsz, self.gen_len, n_kv, head_dim).transpose(1, 2)
            cos, sin = self.layers[idx].self_attn.rotary_emb(k, seq_len=total_len)
            if pos_ids is None:
                pos_ids = torch.arange(self.prefix_len, total_len, device=raw.device).unsqueeze(0)
            k, _ = apply_rotary_pos_emb(k, k, cos, sin, pos_ids)
            self.k[idx] = k.contiguous()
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
    seq_len,
    temperature,
    allowed_action_token_ids=None,
    allowed_image_token_ids=None,
    phase2_step=None,
    phase2_total=None,
    scheduler=None,
    kv_attention_mask=None,
    prefix_next_logits=None,
    transfer_ratio=0.25,
    action_noise_schedule=None,
    image_only=False,
    action_argmax=False,
):
    """Run one approximate dLLM-cached two-phase denoise iteration.

    In phase 1, V-verify selects image rows only and the action tail stays
    masked. In phase 2, every action row plus the selected image rows gets
    fresh Q/K, attention, and MLP outputs. Other rows reuse cached features.
    """
    base = model.model
    image_len = seq_len - 70
    action_len = 70
    device = input_ids.device

    if input_ids.shape[0] != 1:
        raise ValueError('dLLM V-verify currently supports batch size 1 only')
    if input_ids.shape[1] != seq_len or feature_cache.gen_len != seq_len:
        raise ValueError(
            'dLLM cache requires a full generated suffix of length '
            f'{seq_len}; got input={input_ids.shape[1]}, '
            f'cache={feature_cache.gen_len}'
        )
    if kv_attention_mask is None:
        raise ValueError('dLLM cached steps require a suffix attention mask')

    eoa_index_tuple = torch.where(input_ids_gen == 151845)
    if len(eoa_index_tuple[1]) > 0:
        eoa_index = eoa_index_tuple[1][0]
        #input_ids_gen[:, eoa_index + 1:] = mask_token_id
        input_ids[:, eoa_index + 1:] = mask_token_id

    bsz = input_ids.shape[0]
    gen_len = feature_cache.gen_len
    prefix_len = feature_cache.prefix_len
    total_len = prefix_len + gen_len
    if image_only:
        action_rows = torch.empty(0, dtype=torch.long, device=device)
    else:
        action_rows = torch.arange(image_len, gen_len, device=device)
    num_replace = min(image_len, max(0, int(image_len * transfer_ratio)))

    x = base.embed_tokens(input_ids)
    attn0 = base.layers[0].self_attn
    n_heads, n_kv, head_dim = attn0.num_heads, attn0.num_key_value_heads, attn0.head_dim
    n_rep = n_heads // n_kv
    cos, sin = attn0.rotary_emb(x, seq_len=total_len)

    for idx, layer in enumerate(base.layers):
        attn = layer.self_attn
        residual = x
        x_ln = layer.input_layernorm(x)
        v_new = attn.v_proj(x_ln)
        # --- V-verify: image rows whose Value drifted the most since the cache ---
        if num_replace > 0:
            sim = torch.nn.functional.cosine_similarity(
                v_new[:, :image_len].float(),
                feature_cache.v[idx][:, :image_len].float(),
                dim=-1,
            )
            img_rows = torch.topk(sim[0], k=num_replace, largest=False).indices.sort().values
            rows = torch.cat([img_rows, action_rows])
        else:
            rows = action_rows
        feature_cache.v[idx] = v_new

        if rows.numel() == 0:
            x = residual + feature_cache.attn[idx]
            residual = x
            x = residual + feature_cache.mlp[idx]
            continue

        x_sel = x_ln.index_select(1, rows)
        q = attn.q_proj(x_sel).view(bsz, rows.numel(), n_heads, head_dim).transpose(1, 2)
        k_sel = attn.k_proj(x_sel).view(bsz, rows.numel(), n_kv, head_dim).transpose(1, 2)
        pos = (prefix_len + rows).unsqueeze(0)
        q, k_sel = apply_rotary_pos_emb(q, k_sel, cos, sin, pos)
        feature_cache.k[idx].index_copy_(2, rows, k_sel)

        v_full = v_new.view(bsz, gen_len, n_kv, head_dim).transpose(1, 2)
        key_states = repeat_kv(torch.cat([feature_cache.prefix_kv[idx][0], feature_cache.k[idx]], dim=2), n_rep)
        value_states = repeat_kv(torch.cat([feature_cache.prefix_kv[idx][1], v_full], dim=2), n_rep)
        attn_mask_rows = kv_attention_mask.index_select(2, rows)
        attn_out = torch.nn.functional.scaled_dot_product_attention(
            q.contiguous(),
            key_states.contiguous(),
            value_states.contiguous(),
            attn_mask=attn_mask_rows,
            dropout_p=0.0,
            is_causal=False,
        )
        attn_out = attn.o_proj(attn_out.transpose(1, 2).reshape(bsz, rows.numel(), attn.hidden_size))
        feature_cache.attn[idx].index_copy_(1, rows, attn_out)
        x = residual + feature_cache.attn[idx]

        residual = x
        x_ln2 = layer.post_attention_layernorm(x)
        mlp_out = layer.mlp(x_ln2.index_select(1, rows))
        feature_cache.mlp[idx].index_copy_(1, rows, mlp_out)
        x = residual + feature_cache.mlp[idx]

    x = base.norm(x)
    logits = model.lm_head(x)
    # gen[0] logit comes from the last prefix position (prefix_next_logits);
    # the rest come from the suffix positions, exactly as in the joint branch.
    if prefix_next_logits is None:
        prefix_logit = torch.zeros_like(logits[:, :1, :])
    else:
        prefix_logit = prefix_next_logits.to(device=logits.device, dtype=logits.dtype)
    logits = torch.cat([prefix_logit, logits[:, :seq_len - 1, :]], dim=1)

    if not image_only and allowed_action_token_ids is not None:
        _restrict_logits_to_allowed_ids_(logits[:, -70:, :], allowed_action_token_ids)
    if allowed_image_token_ids is not None:
        _restrict_logits_to_allowed_ids_(
            logits[:, :image_len, :],
            allowed_image_token_ids,
        )

    unknown_map = input_ids_gen == mask_token_id
    mask_ratio = noise_schedule(torch.tensor(ratio))
    temperature = temperature * (1.0 - ratio)

    if image_only:
        sampled_image_ids, probs = _sample_logits_reference(
            logits[:, :image_len, :],
            generator=generator,
        )
        image_unknown_map = unknown_map[:, :image_len]
        sampled_image_ids = torch.where(
            image_unknown_map,
            sampled_image_ids,
            input_ids_gen[:, :image_len],
        )
        sampled_ids = input_ids_gen.clone()
        sampled_ids[:, :image_len] = sampled_image_ids
        sampled_ids[:, image_len + 1:] = mask_token_id
        selected_probs = torch.gather(
            probs,
            -1,
            sampled_image_ids.long()[..., None],
        ).squeeze(-1)
        selected_probs = torch.where(
            image_unknown_map,
            selected_probs,
            torch.finfo(selected_probs.dtype).max,
        )

        mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)
        action_unknown = unknown_map[:, image_len + 1:].sum(dim=-1, keepdim=True)
        image_mask_len = mask_len - action_unknown
        image_unknown = image_unknown_map.sum(dim=-1, keepdim=True)
        image_mask_len = torch.clamp(
            image_mask_len,
            min=torch.zeros_like(image_mask_len),
            max=image_unknown,
        )
        image_masking = mask_by_random_topk(
            image_mask_len,
            selected_probs,
            temperature,
            generator=generator,
        )
        boa_keep = torch.zeros(
            unknown_map[:, image_len:image_len + 1].shape,
            dtype=torch.bool,
            device=unknown_map.device,
        )
        action_masking = torch.ones_like(
            unknown_map[:, image_len + 1:],
            dtype=torch.bool,
        )
    else:
        sampled_ids, probs = _sample_logits_reference(
            logits,
            generator=generator,
            argmax_from=(image_len + 1) if action_argmax else None,
        )
        sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)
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
        if phase2_total and phase2_total > 0:
            action_phase_ratio = (phase2_step + 1) / phase2_total
        else:
            action_phase_ratio = 1.0
        action_schedule = (
            action_noise_schedule
            if action_noise_schedule is not None
            else noise_schedule
        )
        action_mask_ratio = action_schedule(torch.tensor(action_phase_ratio))
        action_mask_len = (action_len * action_mask_ratio).floor().unsqueeze(0).to(logits.device)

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
            temperature,
            generator=generator,
        )
        boa_keep = torch.zeros(
            unknown_map[:, image_len:image_len + 1].shape,
            dtype=torch.bool,
            device=unknown_map.device,
        )
        action_mask_len = torch.clamp(action_mask_len, max=68)
        action_masking = mask_by_random_topk(
            action_mask_len,
            selected_probs[:, image_len + 1:],
            temperature,
            generator=generator,
        )

    masking = torch.cat([image_masking, boa_keep, action_masking], dim=1)
    if scheduler is not None:
        scheduler.step(masking, unknown_map, input_ids_gen, image_len, mask_token_id)

    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)
    input_ids[:, -seq_len:] = input_ids_gen
    return input_ids, input_ids_gen, temperature, sampled_ids


class EmuVLAModel_i_ia_dis_2phase_decoupled_capped(EmuVLAModel):
    def __init__(self, emu_hub, vq_hub, vision_hub, device, window_size=1,
                 fast_path='/data/user/wsong890/user68/project/UniVLA/pretrain/fast',
                 use_mutil_maxnewtokens=False, use_vote_ensemble=False, **kwargs):
        super().__init__(emu_hub, vq_hub, vision_hub, device, fast_path)
        self.window_size = window_size
        torch.set_printoptions(threshold=2000)
        self.vision_queue = Queue(maxsize=self.window_size)
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)
        self.use_mutil_maxnewtokens = use_mutil_maxnewtokens
        self.predict_action_frames = kwargs.get('action_chunk', 10)
        self.max_action_len = kwargs.get('max_action_len', 70)
        self.max_new_tokens = kwargs.get('max_new_tokens', 747 + self.max_action_len)
        self.steps = kwargs.get('steps', 72)
        self.inference_time = []
        self.use_norm_single = kwargs.get('use_norm_single', False)
        self.img_size = kwargs.get('img_size', (200, 200))
        self.wrist_img_size = kwargs.get('wrist_img_size', (80, 80))
        self.image_steps_phase1 = kwargs.get('image_steps_phase1', 32)
        self.image_cap_ratio = kwargs.get('image_cap_ratio', 0.5)
        # Mask schedule for the phase-2 ACTION region only (image keeps cosine).
        # FAST tokens are DCT coefficients ordered low->high frequency, so a
        # front-loaded reveal (e.g. pow0.75 / pow0.5: many commits early, few
        # late) matches their energy compaction better than cosine, which
        # back-loads ~70% of the reveals into the last half of phase-2 steps.
        self.action_noise_schedule = kwargs.get('action_noise_schedule', 'cosine')
        if self.action_noise_schedule == 'custom' and self.steps - self.image_steps_phase1 != 40:
            raise ValueError(
                "action_noise_schedule='custom' requires exactly 40 phase-2 steps "
                "(steps - image_steps_phase1 == 40)"
            )
        self.remdm_strategy = kwargs.get('remdm_strategy', 'none')
        self.remdm_eta = float(kwargs.get('remdm_eta', 0.05))
        self.remdm_temperature = float(kwargs.get('remdm_temperature', 1.0))
        _remdm_temp_end = kwargs.get('remdm_temperature_end', None)
        self.remdm_temperature_end = (
            None if _remdm_temp_end is None else float(_remdm_temp_end)
        )
        self.remdm_temperature_anneal = str(
            kwargs.get('remdm_temperature_anneal', 'step')
        )
        if self.remdm_strategy not in {'none', 'cap', 'rescale', 'confidence', 'loop'}:
            raise ValueError(
                'remdm_strategy must be one of: none, cap, rescale, confidence, loop'
            )
        if not 0.0 <= self.remdm_eta <= 1.0:
            raise ValueError('remdm_eta must be in [0, 1]')
        self.remdm_loop_k = int(kwargs.get('remdm_loop_k', 2))
        self.remdm_loop_tail_freeze = int(kwargs.get('remdm_loop_tail_freeze', 3))
        self.remdm_loop_start_step = int(kwargs.get('remdm_loop_start_step', 0))
        self.action_argmax = bool(kwargs.get('action_argmax', False))
        if self.remdm_loop_k < 1:
            raise ValueError('remdm_loop_k must be >= 1')
        if self.remdm_loop_tail_freeze < 1:
            raise ValueError('remdm_loop_tail_freeze must be >= 1')
        if self.remdm_loop_start_step < 0:
            raise ValueError('remdm_loop_start_step must be >= 0')
        if (
            self.remdm_strategy == 'loop'
            and self.remdm_loop_start_step
            >= self.steps - self.image_steps_phase1 - self.remdm_loop_tail_freeze
        ):
            print(
                '[remdm] WARNING: remdm_loop_start_step >= phase-2 steps - '
                'remdm_loop_tail_freeze; the loop window is empty and '
                'sampling degrades to the baseline sampler'
            )
        if (
            not math.isfinite(self.remdm_temperature)
            or self.remdm_temperature <= 0.0
        ):
            raise ValueError('remdm_temperature must be finite and positive')
        if self.remdm_temperature_anneal not in {'step', 'linear'}:
            raise ValueError(
                "remdm_temperature_anneal must be 'step' or 'linear'"
            )
        if self.remdm_temperature_end is not None:
            if (
                not math.isfinite(self.remdm_temperature_end)
                or self.remdm_temperature_end <= 0.0
            ):
                raise ValueError(
                    'remdm_temperature_end must be finite and positive'
                )
            if self.remdm_strategy == 'none':
                raise ValueError(
                    "remdm_temperature_end requires remdm_strategy != 'none'"
                )
        if self.remdm_strategy != 'none' and not (
            0 <= self.image_steps_phase1 < self.steps
        ):
            raise ValueError('ReMDM requires at least one phase-2 action step')
        self.debug_image = kwargs.get('debug_image', False)
        self.use_kv_cache = kwargs.get('use_kv_cache', True)
        self.remove_action_tail = kwargs.get('remove_action_tail', True)
        # dLLM-Cache (arXiv:2506.06295) can be enabled independently in
        # phase 1 (image-only) and phase 2 (joint image/action). Keep the
        # original flag as a phase-2 compatibility alias.
        legacy_dllm_cache = bool(kwargs.get('use_dllm_cache', False))
        self.use_dllm_cache_phase1 = bool(
            kwargs.get('use_dllm_cache_phase1', False)
        )
        self.use_dllm_cache_phase2 = (
            bool(kwargs.get('use_dllm_cache_phase2', False))
            or legacy_dllm_cache
        )
        self.use_dllm_cache = (
            self.use_dllm_cache_phase1 or self.use_dllm_cache_phase2
        )
        if self.remdm_strategy != 'none' and self.use_dllm_cache:
            raise ValueError(
                'ReMDM does not yet support dLLM feature-cache denoising'
            )
        self.dllm_refresh_interval = max(1, int(kwargs.get('dllm_refresh_interval', 4)))
        self.dllm_transfer_ratio = float(kwargs.get('dllm_transfer_ratio', 0.25))
        if not 0.0 <= self.dllm_transfer_ratio <= 1.0:
            raise ValueError('dllm_transfer_ratio must be in [0, 1]')
        if self.use_dllm_cache and not 0 <= self.image_steps_phase1 <= self.steps:
            raise ValueError(
                'dLLM cache requires 0 <= image_steps_phase1 <= steps'
            )
        if self.use_dllm_cache_phase1 and self.image_steps_phase1 == 0:
            raise ValueError(
                'phase-1 dLLM cache requires image_steps_phase1 > 0'
            )
        if self.use_dllm_cache_phase2 and self.image_steps_phase1 == self.steps:
            raise ValueError(
                'phase-2 dLLM cache requires image_steps_phase1 < steps'
            )
        if self.use_dllm_cache and not self.use_kv_cache:
            print('[dllm-cache] disabled because the prefix KV cache is disabled')
        if self.use_dllm_cache_phase1 and self.remove_action_tail and self.use_kv_cache:
            print('[dllm-cache] phase-1 refreshes retain the full action tail')
        self.dllm_cache_refreshes = 0
        self.dllm_cache_skips = 0
        self.dllm_cache_phase1_refreshes = 0
        self.dllm_cache_phase1_skips = 0
        self.dllm_cache_phase2_refreshes = 0
        self.dllm_cache_phase2_skips = 0
        self.remdm_remasks = 0
        self.remdm_unmasks = 0
        self.use_vote_ensemble = kwargs.get('use_vote_ensemble', use_vote_ensemble)
        self.ensemble_mode = kwargs.get('ensemble_mode', 'lasthalf_maxgap')
        self.ensemble_topk = kwargs.get('ensemble_topk', 5)
        # Self-rewarding SMC (arXiv:2602.01849) over phase-2 action denoising:
        # N particles explore reveal trajectories in parallel, weighted by the
        # accumulated confidence of their committed action tokens.
        self.smc_particles = int(kwargs.get('smc_particles', 1))
        self.smc_resample_threshold = float(
            kwargs.get('smc_resample_threshold', 0.5)
        )
        self.smc_action_temperature = float(
            kwargs.get('smc_action_temperature', 1.0)
        )
        self.smc_resample_interval = int(kwargs.get('smc_resample_interval', 1))
        self.smc_weight_mode = str(kwargs.get('smc_weight_mode', 'commit'))
        self.smc_shared_image = bool(kwargs.get('smc_shared_image', False))
        self.smc_blend_alpha = float(kwargs.get('smc_blend_alpha', 0.5))
        self.smc_hole_debit = str(kwargs.get('smc_hole_debit', 'recommit'))
        if self.smc_hole_debit not in {'recommit', 'remask'}:
            raise ValueError("smc_hole_debit must be 'recommit' or 'remask'")
        if self.smc_weight_mode not in {'commit', 'state', 'blend', 'latest'}:
            raise ValueError(
                "smc_weight_mode must be 'commit', 'state', 'blend' or 'latest'"
            )
        if not 0.0 <= self.smc_blend_alpha <= 1.0:
            raise ValueError('smc_blend_alpha must be in [0, 1]')
        if self.smc_particles < 1:
            raise ValueError('smc_particles must be >= 1')
        if self.smc_resample_interval < 1:
            raise ValueError('smc_resample_interval must be >= 1')
        if not 0.0 < self.smc_resample_threshold <= 1.0:
            raise ValueError('smc_resample_threshold must be in (0, 1]')
        if (
            not math.isfinite(self.smc_action_temperature)
            or self.smc_action_temperature <= 0.0
        ):
            raise ValueError('smc_action_temperature must be finite and positive')
        if self.smc_particles > 1:
            if not 0 <= self.image_steps_phase1 < self.steps:
                raise ValueError(
                    'SMC particle sampling requires at least one phase-2 '
                    'action step'
                )
            if self.use_dllm_cache:
                raise ValueError(
                    'SMC particle sampling does not yet support dLLM '
                    'feature-cache denoising'
                )
            if self.remdm_strategy not in {'none', 'loop'}:
                raise ValueError(
                    "SMC particle sampling supports remdm_strategy 'none' or "
                    "'loop' only (the ReMDM posterior strategies keep "
                    'per-sequence state that is not particle-aware)'
                )
            if self.use_vote_ensemble:
                raise ValueError(
                    'SMC particle sampling and the vote ensemble are mutually '
                    'exclusive (both select among candidate action chunks)'
                )
            if self.smc_shared_image and not self.use_kv_cache:
                raise ValueError(
                    'smc_shared_image requires the prefix KV cache (the '
                    'two-pass split extends it with the image rows)'
                )
            if self.action_argmax:
                print(
                    '[smc] WARNING: --action_argmax limits particle diversity '
                    'to reveal-order and image-sampling noise'
                )
        if self.smc_particles <= 1 and self.smc_shared_image:
            print('[smc] smc_shared_image ignored with a single particle')
            self.smc_shared_image = False
        self.smc_resamples = 0
        self.smc_phase2_steps = 0
        self.best_step_counter = {}
        self.kv_cache_hits = 0
        self.kv_cache_misses = 0
        self.kv_cache_prefix_tokens = 0
        self.kv_cache_suffix_tokens = 0
        self.count = 0
        self.scheduler = DenoiseScheduler(
            mode='image_cap',
            image_len=747,
            action_len=70,
            image_cap_ratio=self.image_cap_ratio,
        )
        print('use EmuVLAModel_i_ia_dis_2phase_decoupled_capped')
        print('self.window_size:', self.window_size)
        print('self.predict_action_frames:', self.predict_action_frames)
        print('self.max_new_tokens:', self.max_new_tokens)
        print('self.steps:', self.steps)
        print('self.image_steps_phase1:', self.image_steps_phase1)
        print('self.image_cap_ratio:', self.image_cap_ratio)
        print('action_noise_schedule:', self.action_noise_schedule)
        print('remdm_strategy:', self.remdm_strategy)
        print('remdm_eta:', self.remdm_eta)
        print('remdm_temperature:', self.remdm_temperature)
        print('remdm_temperature_end:', self.remdm_temperature_end)
        print('remdm_temperature_anneal:', self.remdm_temperature_anneal)
        print('remdm_loop_k:', self.remdm_loop_k)
        print('remdm_loop_tail_freeze:', self.remdm_loop_tail_freeze)
        print('remdm_loop_start_step:', self.remdm_loop_start_step)
        print('action_argmax:', self.action_argmax)
        print('smc_particles:', self.smc_particles)
        print('smc_resample_threshold:', self.smc_resample_threshold)
        print('smc_action_temperature:', self.smc_action_temperature)
        print('smc_resample_interval:', self.smc_resample_interval)
        print('smc_weight_mode:', self.smc_weight_mode)
        print('smc_blend_alpha:', self.smc_blend_alpha)
        print('smc_hole_debit:', self.smc_hole_debit)
        print('smc_shared_image:', self.smc_shared_image)
        print('debug_image:', self.debug_image)
        print('use_kv_cache:', self.use_kv_cache)
        print('remove_action_tail:', self.remove_action_tail)
        print('use_dllm_cache:', self.use_dllm_cache)
        print('use_dllm_cache_phase1:', self.use_dllm_cache_phase1)
        print('use_dllm_cache_phase2:', self.use_dllm_cache_phase2)
        print('dllm_refresh_interval:', self.dllm_refresh_interval)
        print('dllm_transfer_ratio:', self.dllm_transfer_ratio)
        print('use_vote_ensemble:', self.use_vote_ensemble)
        print('ensemble_mode:', self.ensemble_mode)
        print('ensemble_topk:', self.ensemble_topk)

    def _record_best_step(self, step):
        s = int(step)
        self.best_step_counter[s] = self.best_step_counter.get(s, 0) + 1

    def print_best_step_stats(self):
        if not self.best_step_counter:
            return
        total = sum(self.best_step_counter.values())
        stats = {f'step_{s}': f'{c}/{total}' for s, c in sorted(self.best_step_counter.items())}
        print('[vote_ensemble] best_step_stats:', stats)

    def _dtw(self, a, b):
        n, m = len(a), len(b)
        dist = np.full((n + 1, m + 1), np.inf)
        dist[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = np.linalg.norm(a[i - 1] - b[j - 1])
                dist[i, j] = cost + min(dist[i - 1, j], dist[i, j - 1], dist[i - 1, j - 1])
        return dist[n, m]

    def _dtw_pairwise_matrix(self, actions_3d):
        count = actions_3d.shape[0]
        matrix = np.zeros((count, count), dtype=np.float64)
        for i in range(count):
            for j in range(i + 1, count):
                distance = self._dtw(actions_3d[i], actions_3d[j])
                matrix[i, j] = distance
                matrix[j, i] = distance
        return matrix

    def _decode_action_pred_from_outputs(self, outputs, last_token_id):
        eoa_token_index = torch.where(outputs == self.eoa_token_id)[1]
        if len(eoa_token_index) == 0:
            return False, None, None
        orig_outputs = outputs[:, :eoa_token_index[0] + 1].clone()
        outputs = outputs[:, :eoa_token_index[0] + 1]
        boa_index = torch.where(outputs == torch.tensor(self.boa_token_id, dtype=outputs.dtype, device=outputs.device))
        eoa_index = torch.where(outputs == torch.tensor(self.eoa_token_id, dtype=outputs.dtype, device=outputs.device))
        if len(boa_index[1]) == 0 or len(eoa_index[1]) == 0:
            print('[phase2 vote] invalid boa/eoa slice')
            return False, None, None
        outputs = outputs[:, boa_index[1][0] + 1:eoa_index[1][0]]
        orig_outputs = orig_outputs[:, boa_index[1][0] + 1:eoa_index[1][0] + 1]
        last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
        processed_outputs = last_token_id_tensor - outputs
        action_outputs = self.action_tokenizer.decode(
            processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
        )
        action = action_outputs[0]
        if self.use_norm_single:
            action = self.unormalize_action_libero10(action)
        else:
            action = self.unormalize_action(action)
        action[..., -1] = np.where(action[..., -1] > 0, 1, -1)
        action_pred = action[0:1] if self.use_one_step else action
        return True, action_pred, orig_outputs

    @torch.inference_mode()
    def step(self, obs, goal):
        # inference_mode matters here: the full-prefix KV prefill
        # (prepare_denoise_kv_cache_full) used to run in grad mode, so its
        # past_key_values carried grad_fn and pinned the entire ~770-token
        # 32-layer prefill activation graph (>1 GiB) for the whole denoise
        # loop -- the main driver of the mid-episode OOMs on 24 GiB cards.
        if self.debug_image:
            image = Image.fromarray(obs['full_image'])
            image.save(f'./image_log/image_origin/obs_{self.count:03d}.jpg')

        image_code, gripper_code = self.preprocess(obs, self.img_size, self.wrist_img_size)
        if self.use_kv_cache and not self.debug_image:
            self.image_tokenizer = self.image_tokenizer.cpu()
            torch.cuda.empty_cache()
        prompt, neg_prompt = goal, ''
        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None

        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')

        if self.video_mode:
            kwargs = dict(mode='VLA_Video', padding='longest')
            pos_inputs = self.processor.video_process(
                text=prompt,
                video_tokens=video_code,
                gripper_tokens=gripper_code,
                context_frames=self.context_frames,
                frames=self.predict_frames,
                return_tensors='pt',
                **kwargs,
            )
        else:
            pos_inputs = self.processor.video_process(
                text=prompt,
                video_tokens=video_code,
                gripper_tokens=gripper_code,
                context_frames=self.context_frames,
                frames=self.predict_frames,
                return_tensors='pt',
                **self.kwargs,
            )
            _ = self.processor.video_process(
                text=neg_prompt,
                video_tokens=video_code,
                gripper_tokens=gripper_code,
                context_frames=self.context_frames,
                frames=self.predict_frames,
                return_tensors='pt',
                **self.kwargs,
            )

        if self.video_mode:
            self.add_image(pos_inputs)
            history = self.get_history()
            action_history = self.get_action_history()
            all_input_ids = [text_tokens['input_ids']]
            all_token_type_ids = [text_tokens['token_type_ids']]
            all_attention_mask = [text_tokens['attention_mask']]

            for i in range(len(history)):
                img_input_ids = history[i]['input_ids']
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                if i == 0:
                    img_input_ids = img_input_ids[:, :-1]
                    img_token_type_ids = img_token_type_ids[:, :-1]
                    img_attention_mask = img_attention_mask[:, :-1]

                if i > 0 and i < len(action_history) + 1 and self.vision_queue.maxsize > 1:
                    act_input_ids = action_history[i - 1]
                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)
                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    all_input_ids.append(img_input_ids)
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)

            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = torch.cat(all_input_ids, dim=1)
            final_inputs['token_type_ids'] = torch.cat(all_token_type_ids, dim=1)
            final_inputs['attention_mask'] = torch.cat(all_attention_mask, dim=1)
        else:
            final_inputs = pos_inputs
            history = [pos_inputs]

        last_token_id = self.tokenizer.pad_token_id - 1
        allowed_action_token_ids = list(range(last_token_id - self.action_tokenizer.vocab_size + 1, last_token_id + 1)) + [self.eoa_token_id]
        allowed_image_token_ids = list(range(151854, 184622)) + [self.img_token_id, self.eof_token_id] + [16, 9, 15, 17, 20]
        mask_schedule = get_mask_chedule('cosine')
        #mask_schedule = get_mask_chedule('linear')
        action_mask_schedule = get_mask_chedule(self.action_noise_schedule)
        temperature = 1
        seq_len = 747 + 70
        mask_token_id = 151848
        if (
            self.remdm_strategy != 'none'
            and mask_token_id in allowed_action_token_ids
        ):
            raise ValueError(
                'ReMDM clean candidates must exclude the mask token'
            )
        input_ids_gen = make_mask(
            history[0]['input_ids'],
            mask_token_id,
            mask_begin=151852,
            mask_end=151853,
            new_action_len=70,
        ).to(self.device)
        prefix_input_ids = final_inputs['input_ids'].to(self.device)
        kv_cache = prepare_denoise_kv_cache_full(self.model, prefix_input_ids) if self.use_kv_cache else None
        if kv_cache is not None:
            input_ids = input_ids_gen.clone().to(self.device)
            kv_attention_mask = _cached_suffix_attention_mask(
                self.model,
                kv_cache['cached_prefix_input_ids'],
                input_ids,
            )
            self.kv_cache_hits += 1
            self.kv_cache_prefix_tokens += kv_cache['cached_prefix_input_ids'].shape[1]
            self.kv_cache_suffix_tokens += input_ids.shape[1]
        else:
            input_ids = torch.cat([prefix_input_ids, input_ids_gen], dim=1).to(self.device)
            kv_attention_mask = None
            if self.use_kv_cache:
                self.kv_cache_misses += 1

        # Vary the seed per env step: a fixed seed makes the ReMDM
        # remask/reveal pattern one deterministic template repeated for every
        # action chunk of the whole evaluation (the thresholds are
        # state-independent), while staying reproducible across runs.
        generator = torch.Generator(device=self.device).manual_seed(
            42 + self.rollout_step_counter
        )
        phase2_total = self.steps - self.image_steps_phase1
        phase2_raw_chunks = []
        remdm_confidence = None
        if self.remdm_strategy == 'confidence':
            remdm_confidence = torch.full(
                (input_ids_gen.shape[0], 69),
                float('inf'),
                dtype=torch.float32,
                device=input_ids_gen.device,
            )
        remdm_step_stats = {'remasked': 0, 'unmasked': 0}
        smc_active = self.smc_particles > 1
        smc_log_weights = None
        smc_traj_logprob = None
        smc_traj_tokens = None
        smc_state_prev = None
        smc_state_count = None
        smc_pos_logprob = None
        smc_pos_active = None
        smc_step_stats = {} if smc_active else None

        # Each phase has an independent enable flag and refresh cadence.
        dllm_active_phase1 = self.use_dllm_cache_phase1 and kv_cache is not None
        dllm_active_phase2 = self.use_dllm_cache_phase2 and kv_cache is not None
        dllm_feature_cache = None

        with torch.no_grad():
            start = time.perf_counter()
            total_steps = self.steps
            phase1_done = False
            for step in range(total_steps):
                ratio = 1.0 * (step + 1) / total_steps
                image_only = step < self.image_steps_phase1
                phase2_step = step - self.image_steps_phase1 if not image_only else None

                if smc_active and not image_only and input_ids.shape[0] == 1:
                    # SR-SMC fork at phase-2 start: per-particle suffix state,
                    # shared read-only prefix KV via broadcast views (phase 1
                    # stays single-trajectory).  In shared-image mode the KV
                    # and mask stay batch-1; the denoiser broadcasts its own
                    # per-step extended cache instead.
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

                if not image_only and phase2_step == 0:
                    # Never carry phase-1 features into the joint phase.
                    dllm_feature_cache = None
                dllm_active = (
                    dllm_active_phase1 if image_only else dllm_active_phase2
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
                    # ---- dLLM-Cache cached step: V-verify partial update ----
                    input_ids, input_ids_gen, temperature, sampled_ids = denoise_2phase_dllm_cached(
                        self.model,
                        input_ids,
                        input_ids_gen,
                        dllm_feature_cache,
                        generator,
                        ratio,
                        mask_token_id,
                        mask_schedule,
                        seq_len,
                        temperature,
                        allowed_action_token_ids,
                        allowed_image_token_ids,
                        phase2_step=phase2_step,
                        phase2_total=phase2_total,
                        scheduler=self.scheduler,
                        kv_attention_mask=kv_attention_mask,
                        prefix_next_logits=kv_cache['prefix_next_logits'],
                        transfer_ratio=self.dllm_transfer_ratio,
                        action_noise_schedule=action_mask_schedule,
                        image_only=image_only,
                        action_argmax=self.action_argmax,
                    )
                    self.dllm_cache_skips += 1
                    if image_only:
                        self.dllm_cache_phase1_skips += 1
                    else:
                        self.dllm_cache_phase2_skips += 1
                else:
                    def _joint_step():
                        return denoise_2phase_decoupled_capped(
                            self.model,
                            input_ids,
                            input_ids_gen,
                            None,
                            generator,
                            ratio,
                            mask_token_id,
                            mask_schedule,
                            seq_len,
                            temperature,
                            allowed_action_token_ids,
                            allowed_image_token_ids,
                            image_only=image_only,
                            step_info={'step': step, 'total': total_steps},
                            phase2_step=phase2_step,
                            phase2_total=phase2_total,
                            scheduler=self.scheduler,
                            past_key_values=kv_cache['past_key_values'] if kv_cache is not None else None,
                            cached_prefix_input_ids=kv_cache['cached_prefix_input_ids'] if kv_cache is not None else None,
                            kv_attention_mask=kv_attention_mask,
                            prefix_next_logits=kv_cache['prefix_next_logits'] if kv_cache is not None else None,
                            # Feature capture must cover the full suffix in
                            # phase 1, even when the normal path removes the
                            # still-masked action tail for efficiency.
                            remove_action_tail=(
                                self.remove_action_tail
                                and not (image_only and dllm_active)
                            ),
                            action_noise_schedule=action_mask_schedule,
                            remdm_strategy=self.remdm_strategy,
                            remdm_eta=self.remdm_eta,
                            remdm_temperature=self.remdm_temperature,
                            remdm_temperature_end=self.remdm_temperature_end,
                            remdm_temperature_anneal=self.remdm_temperature_anneal,
                            remdm_confidence=remdm_confidence,
                            remdm_stats=remdm_step_stats,
                            remdm_loop_k=self.remdm_loop_k,
                            remdm_loop_tail_freeze=self.remdm_loop_tail_freeze,
                            remdm_loop_start_step=self.remdm_loop_start_step,
                            smc_stats=smc_step_stats,
                            smc_action_temperature=self.smc_action_temperature,
                            smc_shared_image=self.smc_shared_image,
                            action_argmax=self.action_argmax,
                        )

                    if dllm_refresh:
                        # ---- dLLM-Cache refresh step: joint denoise + feature capture ----
                        if dllm_feature_cache is None:
                            dllm_feature_cache = DllmFeatureCache(
                                self.model,
                                kv_cache['past_key_values'],
                                kv_cache['cached_prefix_input_ids'].shape[1],
                                seq_len,
                            )
                        input_ids, input_ids_gen, temperature, sampled_ids = dllm_feature_cache.capture_refresh(_joint_step)
                        self.dllm_cache_refreshes += 1
                        if image_only:
                            self.dllm_cache_phase1_refreshes += 1
                        else:
                            self.dllm_cache_phase2_refreshes += 1
                    else:
                        input_ids, input_ids_gen, temperature, sampled_ids = _joint_step()

                if smc_active and smc_log_weights is not None and not image_only:
                    # SR-SMC re-weight, then resample ancestors on ESS
                    # collapse (Eq. 14) at the configured cadence.  'commit'
                    # accumulates confidence at commit time (Eq. 13); 'state'
                    # uses the potential ratio of the current committed-span
                    # likelihood; 'blend' mixes both so noisy early commit
                    # scores can be tempered by later-context re-scoring.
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
                        # Swap ledger.  smc_hole_debit picks when a remasked
                        # token's old commit confidence leaves the weight:
                        # 'recommit' holds it until the slot re-commits
                        # (atomic new-old swap); 'remask' debits immediately.
                        # EOA-span shrink always debits immediately.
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
                            smc_log_weights.zero_()
                            self.smc_resamples += 1

                if self.use_vote_ensemble and not image_only:
                    has_eoa, step_action_pred, _ = self._decode_action_pred_from_outputs(sampled_ids, last_token_id)
                    if has_eoa and step_action_pred is not None:
                        phase2_raw_chunks.append({
                            'step': step,
                            'action': step_action_pred.reshape(-1).astype(np.float32),
                        })

                if self.debug_image and not image_only and not phase1_done:
                    phase1_done = True
                    img_index = torch.where(sampled_ids == torch.tensor(self.img_token_id, dtype=sampled_ids.dtype, device=sampled_ids.device))
                    eof_index = torch.where(sampled_ids == torch.tensor(self.eof_token_id, dtype=sampled_ids.dtype, device=sampled_ids.device))
                    if len(img_index[1]) > 0 and len(eof_index[1]) > 0:
                        image_1 = input_ids_gen.clone()[:, img_index[1][0] + 1:eof_index[1][0]] - self.bov_token_id
                        image_1 = torch.where(image_1 < 0, torch.tensor(5, device=image_1.device), image_1)
                        image_1 = image_1.view(-1, 25, 25).cpu()
                        self.image_tokenizer = self.image_tokenizer.cpu()
                        with torch.no_grad():
                            recon = self.image_tokenizer.decode(image_1)
                            recon_images = self.image_processor.postprocess(recon)['pixel_values']
                        self.image_tokenizer = self.image_tokenizer.cuda()
                        for im in recon_images:
                            im.save(f'./image_log/image_phase1/image_phase1_{self.count:03d}.jpg')
                            self.count += 1

            self.remdm_remasks += int(remdm_step_stats['remasked'])
            self.remdm_unmasks += int(remdm_step_stats['unmasked'])
            if (
                smc_active
                and smc_traj_logprob is not None
                and sampled_ids.shape[0] > 1
            ):
                # Final SR-SMC selection: length-fair mean confidence over
                # the executed span.  'state' scores the FINAL context's
                # assessment; 'commit' the accumulated commit-time trajectory;
                # 'blend' mixes both means.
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
                best_particle = int(torch.argmax(smc_scores).item())
                outputs = sampled_ids[best_particle:best_particle + 1]
            else:
                outputs = sampled_ids
            elapsed = time.perf_counter() - start
            self.inference_time.append(outputs.shape[-1] / elapsed)

        if self.use_vote_ensemble:
            phase2_mid = self.image_steps_phase1 + phase2_total // 2
            phase2_raw_chunks = [c for c in phase2_raw_chunks if c['step'] >= phase2_mid]
            count = len(phase2_raw_chunks)
            if count >= 2:
                actions = np.stack([c['action'] for c in phase2_raw_chunks])
                if self.ensemble_mode.endswith('_dtw'):
                    dist_matrix = self._dtw_pairwise_matrix(actions.reshape(count, self.predict_action_frames, self.action_dim))
                else:
                    diff = actions[:, np.newaxis, :] - actions[np.newaxis, :, :]
                    dist_matrix = np.linalg.norm(diff, axis=2)
                np.fill_diagonal(dist_matrix, 0.0)
                mean_scores = dist_matrix.sum(axis=1) / (count - 1)
                sorted_indices = np.argsort(mean_scores)
                if self.ensemble_mode.replace('_dtw', '') == 'topk':
                    inlier_indices = sorted_indices[:min(self.ensemble_topk, count)]
                else:
                    sorted_scores = mean_scores[sorted_indices]
                    if len(sorted_scores) > 1:
                        gaps = sorted_scores[1:] - sorted_scores[:-1]
                        max_gap_idx = int(np.argmax(gaps))
                        main_cluster_mask = np.zeros(count, dtype=bool)
                        main_cluster_mask[sorted_indices[:max_gap_idx + 1]] = True
                    else:
                        main_cluster_mask = np.ones(count, dtype=bool)
                    inlier_indices = np.where(main_cluster_mask)[0]
                if len(inlier_indices) > 1:
                    inlier_dist = dist_matrix[np.ix_(inlier_indices, inlier_indices)]
                    np.fill_diagonal(inlier_dist, 0.0)
                    mean_within_cluster = inlier_dist.sum(axis=1) / (len(inlier_indices) - 1)
                    best_chunk_idx = inlier_indices[int(np.argmin(mean_within_cluster))]
                else:
                    best_chunk_idx = inlier_indices[0]
                action_pred = phase2_raw_chunks[best_chunk_idx]['action'].reshape(self.predict_action_frames, self.action_dim)
                self._record_best_step(phase2_raw_chunks[best_chunk_idx]['step'])
                orig_outputs = outputs
            else:
                has_eoa, action_pred, orig_outputs = self._decode_action_pred_from_outputs(outputs, last_token_id)
                if not has_eoa or action_pred is None or orig_outputs is None:
                    has_eoa, action_pred, orig_outputs = self._decode_action_pred_from_outputs(
                        torch.cat([
                            outputs,
                            torch.tensor(self.eoa_token_id, dtype=outputs.dtype, device=outputs.device).view(1, 1),
                        ], dim=1),
                        last_token_id,
                    )
        else:
            has_eoa, action_pred, orig_outputs = self._decode_action_pred_from_outputs(outputs, last_token_id)
            if not has_eoa or action_pred is None or orig_outputs is None:
                print('find no eoa')
                has_eoa, action_pred, orig_outputs = self._decode_action_pred_from_outputs(
                    torch.cat([
                        outputs,
                        torch.tensor(self.eoa_token_id, dtype=outputs.dtype, device=outputs.device).view(1, 1),
                    ], dim=1),
                    last_token_id,
                )

        if self.video_mode and orig_outputs is not None:
            self.add_action(orig_outputs.detach().cpu())
        self.rollout_step_counter += 1
        return action_pred

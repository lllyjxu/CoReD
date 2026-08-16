from re import T
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import io
import torch.nn.functional as F
from networks.base_model import BaseModel

from transformers import CLIPProcessor, CLIPModel
from peft import LoraConfig, get_peft_model, PromptEncoderConfig

class Adapter(nn.Module):
    def __init__(self, c_in, reduction=4):
        super(Adapter, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(c_in, c_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_in // reduction, c_in, bias=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.fc(x)
        return x

class CoReD(nn.Module):
    def __init__(self, name='openai/clip-vit-large-patch14', num_classes=1, lora_r=16, lora_alpha=32, lora_dropout=0.05, isTrain=True, prompt_length=4, prompt_dim=768):
        super(CoReD, self).__init__()
        self.model = CLIPModel.from_pretrained(name)
        self.processor = CLIPProcessor.from_pretrained(name)
        # Freeze original backbone
        for param in self.model.vision_model.parameters():
            param.requires_grad = False
        for param in self.model.text_model.parameters():
            param.requires_grad = False
        for param in self.model.visual_projection.parameters():
            param.requires_grad = False
        for param in self.model.text_projection.parameters():
            param.requires_grad = False
        self.model.logit_scale.requires_grad_(False)
        
        lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=['q_proj','k_proj','v_proj'],
                lora_dropout=lora_dropout,
                bias="none",
            )
        self.model.vision_model = get_peft_model(self.model.vision_model, lora_config)

        # Add prompt parameters for each attention layer
        self.prompt_length = prompt_length
        self.prompt_dim = prompt_dim
        self.num_layers = self.model.text_model.config.num_hidden_layers
        
        # Create learnable prompt embeddings for each layer
        self.deep_prompts = nn.ParameterList()
        # for _ in range(self.num_layers):
        for _ in range(1):
            # [prompt_length, prompt_dim]
            prompt = nn.Parameter(torch.randn(prompt_length, prompt_dim))
            nn.init.normal_(prompt, mean=0.0, std=0.02)
            self.deep_prompts.append(prompt)
        
        # The last layer vector addition adapter of the image encoder
        self.model.adapter = Adapter(768, 4).to(self.model.dtype)
        self.model.adapter_alpha = nn.Parameter(torch.tensor(-10.0))

        # Classification head
        self.model.fc = nn.Linear(self.model.visual_projection.out_features, num_classes)
        torch.nn.init.normal_(self.model.fc.weight.data, 0.0, 0.02)

        for param in self.model.fc.parameters():
            param.requires_grad = True 
        for param in self.model.adapter.parameters():
            param.requires_grad = True 
        # Ensure prompt parameters are trainable
        for prompt in self.deep_prompts:
            prompt.requires_grad = True

# Insert Prompt before the text
    def encode_text(self, input_ids, attention_mask):
        embed_module = self.model.text_model.embeddings
        inputs_embeds = embed_module(input_ids) 
        
        # Assembling Prompt
        batch_size = inputs_embeds.shape[0]
        device = inputs_embeds.device
        dtype = inputs_embeds.dtype
        
        prompt = self.deep_prompts[0]
        prompt_expanded = prompt.unsqueeze(0).expand(batch_size, -1, -1).to(device=device, dtype=dtype)
        
        inputs_embeds_with_prompt = torch.cat([prompt_expanded, inputs_embeds], dim=1)
        
        # Attention Mask Construction
        
        tgt_len = inputs_embeds_with_prompt.shape[1]
        bsz = batch_size
        
        causal_mask = torch.triu(
            torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device), 
            diagonal=1
        )
        combined_mask = causal_mask.unsqueeze(0).unsqueeze(0).expand(bsz, 1, tgt_len, tgt_len)
        
        # Construct the Padding Mask
        prompt_pad_mask = torch.zeros((bsz, self.prompt_length), dtype=torch.bool, device=device)
        text_pad_mask = (attention_mask == 0) 
        full_pad_mask = torch.cat([prompt_pad_mask, text_pad_mask], dim=1)
        full_pad_mask_4d = full_pad_mask.unsqueeze(1).unsqueeze(2)
        attention_mask_with_prompt = combined_mask | full_pad_mask_4d

        # Call the Encoder
        encoder_outputs = self.model.text_model.encoder(
            inputs_embeds=inputs_embeds_with_prompt, 
            attention_mask=attention_mask_with_prompt,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True
        )
        
        # Obtain the output and perform Pooling
        last_hidden_state = encoder_outputs.last_hidden_state

        # Pooling
        text_embeds = last_hidden_state[:, 0, :] 

        # Projection
        text_embeds = self.model.text_projection(text_embeds)
        
        return text_embeds

# Add the adapter after the embedding process
    def encode_image(self, img):
        vision_outputs = self.model.vision_model(
            pixel_values=img,
            output_attentions    = self.model.config.output_attentions,
            output_hidden_states = self.model.config.output_hidden_states,
            return_dict          = self.model.config.use_return_dict,
        )
        pooled_output = vision_outputs[1]  # pooled_output
        image_features = self.model.visual_projection(pooled_output)
        x = self.model.adapter(image_features)
        ratio = torch.sigmoid(self.model.adapter_alpha)/10
        image_features = ratio * x + (1 - ratio) * image_features
        return image_features
 
    def forward(self, img, input_ids, attention_mask, cla=False):        
        image_embeds = self.encode_image(img)
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        classhead = self.model.fc(image_embeds)
        
        if cla: return classhead.squeeze(1)
        # Encode text
        text_embeds = self.encode_text(input_ids, attention_mask)
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)


        logits_per_text = torch.matmul(text_embeds, image_embeds.t()) * self.model.logit_scale.exp()
        logits_per_image = logits_per_text.t()

        return logits_per_image, classhead.squeeze(1)
    
    def forward_eval(self, img):
        image_embeds = self.encode_image(img)
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        classhead = self.model.fc(image_embeds)
        return classhead 
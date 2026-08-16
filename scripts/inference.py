import argparse
import sys
import time
import os
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, accuracy_score

# make sure project root is on python path so that "from data import ..." works
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import create_dataloader
import random
import warnings
warnings.filterwarnings('ignore')

def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
seed_torch(123)

def printSet(set_str):
    set_str = str(set_str)
    num = len(set_str)
    print("="*num*3)
    print(" "*num + set_str)
    print("="*num*3)
    
    
from options.base_options import BaseOptions 

def parse_args():
     # Create a parser
    parser = argparse.ArgumentParser(description='test C2P-CLIP')
    
    # Instantiate BaseOptions and load the basic parameters.
    # This will automatically add all the basic parameters such as mode, arch, dataroot, textroot, and batch_size.
    base_opts = BaseOptions()
    parser = base_opts.initialize(parser)
    
    parser.set_defaults(
        loadSize=224,
        cropSize=224,
        lora_r=6,
        lora_alpha=6,
        lora_dropout=0.8,
    )
    
    parser.add_argument('--model_path'   ,  type=str  , default='https://www.now61.com/f/95OefW/C2P_CLIP_release_20240901.zip' )
    parser.add_argument('--load_clip_path'   ,  type=str  , default='clip-vit-large-patch14')
    
    parser.add_argument('--isTrain', action='store_true', default=False, help='Is it in training mode (False during testing)?')
    args = parser.parse_args()
    
    if not hasattr(args, 'imgroot') or args.imgroot is None:
        args.imgroot = args.dataroot
    
    def print_options(parser, args):
        message = ''
        message += '----------------- Options ---------------\n'
        for k, v in sorted(vars(args).items()):
            comment = ''
            default = parser.get_default(k)
            if v != default:
                comment = '\t[default: %s]' % str(default)
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '----------------- End -------------------'
        print(message)
    print_options(parser, args)
    return args

def load_checkpoint(model, ckpt_path, strict=True):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if isinstance(ckpt, dict):
        if 'model' in ckpt:
            state_dict = ckpt['model']
        elif 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt
    
    if next(iter(state_dict.keys())).startswith('module.'):
        new_state_dict = {}
        for k, v in state_dict.items():
            new_state_dict[k.replace("module.", "", 1)] = v
        state_dict = new_state_dict
    
    model.load_state_dict(state_dict, strict=strict)

from transformers import CLIPModel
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
    def __init__(self, name='openai/clip-vit-large-patch14', num_classes=1, lora_r=16, lora_alpha=32, lora_dropout=0.05, prompt_length=4, prompt_dim=768):
        super(CoReD, self).__init__()
        self.model = CLIPModel.from_pretrained(name)
        self.prompt_length = prompt_length
        self.prompt_dim = prompt_dim
        self.num_layers = self.model.text_model.config.num_hidden_layers
        del self.model.text_model
        del self.model.text_projection
        del self.model.logit_scale

        lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=['q_proj','k_proj','v_proj'],
                lora_dropout=lora_dropout,
                bias="none",
            )
        self.model.vision_model = get_peft_model(self.model.vision_model, lora_config)

        # The last layer vector addition adapter of the image encoder
        self.model.adapter = Adapter(768, 4).to(self.model.dtype)
        self.model.adapter_alpha = nn.Parameter(torch.tensor(-10.0))
        # Classification head
        self.model.fc = nn.Linear(self.model.visual_projection.out_features, num_classes)

        # Freeze all learnable modules for inference
        for param in self.model.parameters():
            param.requires_grad = False

# Add the adapter after the embedding process.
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

    def forward(self, img):
        image_embeds = self.encode_image(img)
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        classhead = self.model.fc(image_embeds)
        return classhead 



if __name__ == '__main__':
    opt = parse_args()
    DetectionTests = {
                   'ForenSynths': { 'dataroot'   : opt.dataroot,
                                    'no_resize'  : True,
                                    'no_crop'    : False,
                                  },
                     }

    model_path = opt.model_path

    # Determine whether it is a local file or a network URL
    if model_path.startswith(('http://', 'https://')):
        print(f"Downloading model from URL: {model_path}")
        state_dict = torch.hub.load_state_dict_from_url(
            model_path, 
            map_location="cpu", 
            progress=True
        )
    else:
        model_path = os.path.abspath(model_path)
    
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 找不到模型文件: {model_path}")

        print(f"Loading model from local file: {model_path}")
    
    model = CoReD(name=opt.clip,
            lora_r=opt.lora_r, lora_alpha=opt.lora_alpha,
            lora_dropout=opt.lora_dropout)
    load_checkpoint(model, opt.model_path, strict=True)
    model = model.cuda()
    model.eval()

    for testSet in DetectionTests.keys():
        dataroot = DetectionTests[testSet]['dataroot']
        printSet(testSet)
        accs = [];aps = []
        print(time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime()))
        for v_id, val in enumerate(os.listdir(dataroot)):
            opt.dataroot = '{}/{}'.format(dataroot, val)
            opt.classes  = '' #os.listdir(opt.dataroot) if multiclass[v_id] else ['']
            opt.no_resize = DetectionTests[testSet]['no_resize']
            opt.no_crop   = DetectionTests[testSet]['no_crop']
            data_loader = create_dataloader(opt)
            with torch.no_grad():
                y_true, y_pred = [], []
                # for img, label, path in data_loader:
                for path, img, _, _, _, label in data_loader:
                    y_pred.extend(  model(img.cuda()).sigmoid().flatten().tolist() ) 
                    y_true.extend(label.flatten().tolist())
            y_true, y_pred = np.array(y_true), np.array(y_pred)
            r_acc = accuracy_score(y_true[y_true==0], y_pred[y_true==0] > 0.5)
            f_acc = accuracy_score(y_true[y_true==1], y_pred[y_true==1] > 0.5)
            acc = accuracy_score(y_true, y_pred > 0.5)
            ap = average_precision_score(y_true, y_pred)
            # print(y_true,'\n', y_pred, '\n', y_pred_2d)

            accs.append(acc);aps.append(ap)
            print("({} {:12}) acc: {:.2f}; ap: {:.2f}".format(v_id, val, acc*100, ap*100))
        print("({} {:10}) acc: {:.2f}; ap: {:.2f}".format(v_id+1,'Mean', np.array(accs).mean()*100, np.array(aps).mean()*100));print('*'*25) 


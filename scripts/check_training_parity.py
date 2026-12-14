"""CPU-only parity against the actual training loader; no model weights or ROS."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision.transforms.v2 import Resize
from transformers import AutoProcessor

from lingbot_pillow_inference.model import PROJECT, PROMPT, PillowPolicy, data_namespace
from lingbot_pillow_inference.training_client import load_episode,frames_from_row
from lingbotvla.data.vla_data.base_dataset import VLADataset
from lingbotvla.data.vla_data.utils import FeatureTransform
from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True)
    args=parser.parse_args()
    assets=PROJECT/'assets'
    config=yaml.safe_load((assets/'training_config.yaml').read_text())
    model=LingbotVLAV2Config(**config['model'],**config['train'])
    model.tokenizer_path=str(assets/'Qwen3-VL-4B-Instruct')
    data=data_namespace(config['data'])
    processor=AutoProcessor.from_pretrained(model.tokenizer_path,local_files_only=True)
    service=object.__new__(PillowPolicy)
    service.torch=torch;service.prompt=PROMPT;service.resize=Resize((256,256),antialias=True)
    service.transform=FeatureTransform(str(assets/'robot_config.yaml'),data,model,processor,
        norm_stats_path=str(assets/'norm_stats.json'),use_future_image=False,image_augment=False)
    dataset=VLADataset(args.dataset,data.data_name,data,data.robot_config_root,
        config=model,processor=processor,chunk_size=50,image_size=(256,256),
        use_depth_align=True,use_future_image=True,image_augment=False)
    table,_=load_episode(args.dataset,0)
    reports=[]
    for frame in (0,len(table)-1):
        row=table.slice(frame,1).to_pylist()[0]
        frames=frames_from_row(row);state=np.asarray(row['observation.state'],np.float32)
        actual=service.prepare(state,frames,'RGB');expected=dataset[frame]
        for key in ('images','img_masks','state','lang_tokens','lang_masks','image_grid_thw',
                    'state_joint_mask','action_joint_mask'):
            assert torch.equal(actual[key],expected[key]),(frame,key,float((actual[key].float()-expected[key].float()).abs().max()))
        if frame == 0:
            fixture = PROJECT/'tests/fixtures/preprocess_frame0.npz'
            fixture.parent.mkdir(parents=True,exist_ok=True)
            values = {'raw_state':state, **frames}
            for key in ('images','img_masks','state','lang_tokens','lang_masks','image_grid_thw',
                        'state_joint_mask','action_joint_mask'):
                values['expected__'+key]=expected[key].numpy()
            np.savez_compressed(fixture,**values)
        bgr=service.prepare(state,{name:pixels[...,::-1] for name,pixels in frames.items()},'BGR')
        assert torch.equal(bgr['images'],actual['images'])
        expected_actions=expected['actions'].clone()
        actual['actions']=expected_actions
        restored=service.transform.unapply(actual)
        recorded=np.asarray(table['action'].to_pylist(),np.float32)
        reference=recorded[np.minimum(frame+np.arange(50),len(recorded)-1)]
        np.testing.assert_allclose(restored['action'].numpy(),reference,atol=1e-5,rtol=1e-5)
        reports.append({'frame':frame,'exact_preprocess_parity':True,
                        'roundtrip_error':float(np.abs(restored['action'].numpy()-reference).max())})
    report={'ok':True,'samples':reports,'prompt':PROMPT,'norm_sha256':hashlib.sha256((assets/'norm_stats.json').read_bytes()).hexdigest()}
    (PROJECT/'logs/training_parity.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Export a complete inference checkpoint to BF16 on CPU, preserving all keys."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):value.update(block)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=args.source.resolve();output=args.output.resolve()
    temporary=output.with_name(output.name+'.partial')
    if output.exists() or temporary.exists():raise FileExistsError('Use a new output directory')
    index=json.loads((source/'model.safetensors.index.json').read_text())
    temporary.mkdir(parents=True)
    manifest={'source':str(source),'precision':'bf16','files':{},'keys':len(index['weight_map'])}
    total=0
    for name in sorted(set(index['weight_map'].values())):
        tensors={}
        with safe_open(source/name,framework='pt',device='cpu') as reader:
            for key in reader.keys():
                value=reader.get_tensor(key)
                if value.is_floating_point():value=value.to(torch.bfloat16)
                tensors[key]=value.contiguous()
                total+=value.numel()*value.element_size()
        save_file(tensors,str(temporary/name),metadata={'format':'pt'})
        del tensors
        manifest['files'][name]={'size':(temporary/name).stat().st_size,'sha256':digest(temporary/name)}
        print('EXPORTED',name,manifest['files'][name]['size'],flush=True)
    index.setdefault('metadata',{})['total_size']=total
    (temporary/'model.safetensors.index.json').write_text(json.dumps(index,indent=2))
    config=json.loads((source/'config.json').read_text())
    config['torch_dtype']='bfloat16'
    (temporary/'config.json').write_text(json.dumps(config,indent=2))
    for name in ('config.json','model.safetensors.index.json'):
        manifest['files'][name]={'size':(temporary/name).stat().st_size,'sha256':digest(temporary/name)}
    (temporary/'export_manifest.json').write_text(json.dumps(manifest,indent=2))
    temporary.rename(output)
    print('BF16 EXPORT COMPLETE',output,total,flush=True)


if __name__=='__main__':main()

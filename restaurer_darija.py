"""Reconstruire un candidat depuis le point 2500. Ne remplace pas l'original 2532."""
from pathlib import Path
import json


def restaurer(checkpoint, destination):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    base = 'Qwen/Qwen2.5-Coder-7B-Instruct'
    checkpoint, destination = Path(checkpoint), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    tok = AutoTokenizer.from_pretrained(str(checkpoint))
    ancien = AutoTokenizer.from_pretrained(base).get_vocab()
    nouveau = tok.get_vocab()
    assert len(ancien)==151665 and len(nouveau)==152064
    assert all(nouveau.get(mot)==i for mot,i in ancien.items())
    rows = torch.load(checkpoint/'rows.pt',map_location='cpu',weights_only=True)
    assert len(rows)==2 and all(tuple(x.shape)==(399,3584) and torch.isfinite(x).all() for x in rows)
    net = AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.bfloat16,device_map={'':0})
    with torch.no_grad():
        for couche, poids in zip((net.get_input_embeddings(),net.get_output_embeddings()),rows):
            assert couche.weight.shape[0]==152064
            couche.weight[151665:152064].copy_(poids)
    net = PeftModel.from_pretrained(net,str(checkpoint)).merge_and_unload(safe_merge=True)
    destination.mkdir(parents=True,exist_ok=False)
    net.save_pretrained(destination,safe_serialization=True,max_shard_size='4GB')
    tok.save_pretrained(destination)
    assert AutoTokenizer.from_pretrained(destination).get_vocab()==nouveau
    rapport = dict(etape=2500,etape_finale_historique=2532,anciens_ids_verifies=len(ancien),
                   nouveaux_tokens=len(nouveau)-len(ancien),base=base,revision=net.config._commit_hash)
    (destination/'provenance.json').write_text(json.dumps(rapport,indent=2))
    return rapport


if __name__ == '__main__':
    import sys
    print(restaurer(*sys.argv[1:]))

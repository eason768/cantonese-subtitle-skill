import json,re,struct,sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1])
with (root/'ggml-model.bin').open('rb') as f:
    def ints(n):
        return struct.unpack('<'+'i'*n,f.read(4*n))
    assert ints(1)==(0x67676d6c,)
    keys='n_vocab n_audio_ctx n_audio_state n_audio_head n_audio_layer n_text_ctx n_text_state n_text_head n_text_layer n_mels'.split()
    *dims,fp=ints(11)
    assert fp==1
    mel,fft=ints(2)
    f.seek(4*mel*fft,1)
    (vocab,)=ints(1)
    for i in range(vocab):
        (length,)=ints(1)
        f.seek(length,1)
    offset=f.tell()
    weights={}
    while lead:=f.read(4):
        (ndim,)=struct.unpack('<i',lead)
        size,dtype=ints(2)
        assert 1<=ndim<=3 and 0<size<200 and dtype in (0,1)
        shape=ints(ndim)[::-1]
        name=f.read(size).decode()
        arr=np.fromfile(f,dtype='<f4' if dtype==0 else '<f2',count=int(np.prod(shape))).reshape(shape)
        if name=='encoder.positional_embedding':
            continue
        name=re.sub(r'\.mlp\.0\.', '.mlp1.',name)
        name=re.sub(r'\.mlp\.2\.', '.mlp2.',name)
        if re.fullmatch(r'encoder\.conv[12]\.weight',name):
            arr=arr.transpose(0,2,1)
        elif re.fullmatch(r'encoder\.conv[12]\.bias',name):
            arr=arr.reshape(-1)
        weights[name]=arr.astype(np.float16,copy=False)
    assert len(weights)>400 and 'decoder.token_embedding.weight' in weights
    np.savez(root/'weights.npz',**weights)
    (root/'config.json').write_text(json.dumps(dict(zip(keys,dims)),indent=2)+'\n')
    print(len(weights),'tensors',offset,flush=True)

"""CPU feed-forward weight formats used by the traffic experiment."""

def encode_rows(torch,rows,mode):
    """Input rows are output channels. INT8 uses symmetric per-output-channel scaling."""
    if mode in ("int8","dynamic"):
        peak = rows.abs().amax(1)
        scale = torch.where(peak>0,peak/127,1.).clamp_min(torch.finfo(rows.dtype).tiny)
        return (rows/scale[:,None]).round().clamp(-127,127).to(torch.int8),scale
    return rows.to(torch.bfloat16 if mode=="bf16" else torch.float32),None


class Matrix:
    def __init__(self,torch,inputs,outputs,mode):
        self.torch,self.mode = torch,mode
        # Pinned PyTorch CPU INT8 microkernels use output-channel tiles.
        padded = ((outputs+15)//16)*16 if mode=="int8" else outputs
        dtype = {"ordinary":torch.float32,"fp32":torch.float32,"bf16":torch.bfloat16,
                 "int8":torch.int8,"dynamic":torch.int8}[mode]
        shape = (inputs,outputs) if mode=="ordinary" else (padded,inputs)
        self.weights = torch.empty(shape,dtype=dtype,device="cpu")
        self.outputs = outputs
        self.scale = torch.ones(padded,device="cpu") if mode in ("int8","dynamic") else None
        self.payload_bytes = self.weights.nbytes+(self.scale.nbytes if self.scale is not None else 0)
        if padded>outputs:
            self.weights[outputs:].zero_()

    def put(self,start,rows):
        end = start+len(rows)
        data,scale = encode_rows(self.torch,rows,self.mode)
        if self.mode=="ordinary":
            self.weights[:,start:end].copy_(data.T)
        else:
            self.weights[start:end].copy_(data)
        if scale is not None:
            self.scale[start:end].copy_(scale)

    @property
    def nbytes(self):
        return self.payload_bytes

    def finish(self):
        if self.mode=="dynamic":
            torch = self.torch
            scales = self.scale.double()
            zeros = torch.zeros(self.outputs,dtype=torch.int64,device="cpu")
            q = torch._make_per_channel_quantized_tensor(self.weights,scales,zeros,0)
            self.packed = torch.ops.quantized.linear_prepack(q,None)
            self.payload_bytes = self.weights.nbytes+scales.nbytes+zeros.nbytes
            del self.weights,self.scale

    def __call__(self,x):
        if self.mode=="ordinary":
            return x @ self.weights
        if self.mode=="int8":
            y = self.torch._weight_int8pack_mm(x.reshape(-1,x.shape[-1]),self.weights,self.scale)
            return y[:,:self.outputs].reshape(*x.shape[:-1],self.outputs)
        if self.mode=="dynamic":
            return self.torch.ops.quantized.linear_dynamic(x,self.packed,True)
        if self.mode=="bf16":
            return (x.bfloat16() @ self.weights.T).float()
        return x @ self.weights.T

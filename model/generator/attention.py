import torch
from torch import nn




class CWQ(nn.Module):
    def __init__(
        self,
        emb_dim,
        hidden_dim,
        n_heads=4,
        look_past=2,
        look_future=0,
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm([emb_dim,])
        self.norm_kv = nn.LayerNorm([emb_dim,])
        self.Wq = nn.Linear(emb_dim, hidden_dim)
        self.Wk = nn.Linear(emb_dim, hidden_dim)
        self.Wv = nn.Linear(emb_dim, hidden_dim)
        self.Wo = nn.Linear(hidden_dim, emb_dim)
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.look_past=look_past
        self.look_future=look_future
    
    def forward(self, x):
        # x: [B, C, D, T, F]
        B, C, D, T, F = x.size()

        x = x.permute(0, 3, 4, 1, 2) # [B,T,F,C,D]
        
        x_ref = x[..., :1, :] # [B,T,F,1,D]

        q = self.Wq(self.norm_q(x_ref)).reshape(B, T, F, 1, self.n_heads, self.head_dim).transpose(-2, -3)  # (b,t,f,h,1,d/h)
        x = self.norm_kv(x)
        k = self.Wk(x).reshape(B, T, F, C, self.n_heads, self.head_dim).transpose(-2, -3)  # (b,t,f,h,c,d/h)
        v = self.Wv(x).reshape(B, T, F, C, self.n_heads, self.head_dim).transpose(-2, -3)  # (b,t,f,h,c,d/h)

        for i in range(0,self.look_past):
            for j in range(0,i+1):
                if j ==0:
                    k_past = torch.cat([k[:, 0:1, ...], k], dim=1)
                    v_past = torch.cat([v[:, 0:1, ...], v], dim=1)  
                else:
                    k_past = torch.cat([k[:, 0:1, ...], k_past], dim=1)
                    v_past = torch.cat([v[:, i:i+1, ...], v_past], dim=1)  
  
            k_past = k_past[:, :-(i+1), ...]  # (b,t,f,h,c,d/h)
            v_past = v_past[:, :-(i+1), ...]  # (b,t,f,h,c,d/h)
            if i==0:
                k_new =torch.cat([k,k_past],dim=-2)
                v_new =torch.cat([v,v_past],dim=-2)
            else:
                k_new = torch.cat([k_new,k_past],dim=-2)
                v_new = torch.cat([v_new,v_past],dim=-2)


        for i in range(0,self.look_future):
            for j in range(0,i+1):
                if j ==0:
                    k_future = torch.cat([k,k[:, -1:, ...]], dim=1)
                    v_future = torch.cat([v,v[:, -1:, ...]], dim=1)  
                else:
                    k_future = torch.cat([k_future,k[:, -1:, ...]], dim=1)
                    v_future = torch.cat([v_future,v[:, -1:, ...]], dim=1)  
  
            k_future = k_future[:, :-(i+1), ...]  # (b,t,f,h,c,d/h)
            v_future = v_future[:, :-(i+1), ...]  # (b,t,f,h,c,d/h)

            k_new = torch.cat([k_new,k_future],dim=-2)
            v_new = torch.cat([v_new,v_future],dim=-2)
        



        attn = torch.matmul(q, k_new.transpose(-2, -1)) # (b,t,f,h,1,c)
        attn = torch.mul(attn, self.scale)
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v_new)  # (b,t,f,h,1,d/h)

        out = out.transpose(-2, -3).flatten(-2, -1) # (b,t,f,1,d)
        out = self.Wo(out)  # (b,t,f,1,d)
        
        return (out + x_ref).permute(0, 3, 4, 1, 2)  # [B, 1, D, T, F]
    

        

if __name__=='__main__':
    x = torch.randn(4, 1, 16, 63, 32)
    block = AttentionBlock(16, 32, 4)
    y = block(x)
    print(y.shape)

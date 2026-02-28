import torch
import torch.nn as nn
from torch.nn import functional as F

text = 'Qishi Career Path Club is Great!'

vocab = sorted(list(set(text)))
vocab_size = len(vocab)

stoi = {s:i for i,s in enumerate(vocab)}
itos = {i:s for i,s in enumerate(vocab)}
encode = lambda x: [stoi[s] for s in x]
decode = lambda x: ''.join([itos[i] for i in x])

batch_size = 2
n_head = 4
head_dim = 16
n_embed = 64
block_size = len(text) - 1
n_layer = 4

max_iter = 150
eval_iter = 10
eval_interval = 50

dropout = 0.0
learning_rate = 1e-3
data = torch.tensor(encode(text))
def get_batch():


  n = len(data)
  x = torch.stack([data[:n-1] for _ in range(batch_size)])
  y = torch.stack([data[1:n] for _ in range(batch_size)])

  return x, y

@torch.no_grad
def estimate_loss():
  model.eval()
  losses = torch.zeros(eval_iter)
  for i in range(eval_iter):
    x, y = get_batch()
    logit,loss = model(x,y)
    losses[i] = loss.item()
  model.train()
  return losses.mean()

class causualSelfAttention(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.query = nn.Linear(n_embed,n_embed,bias=False)
    self.key = nn.Linear(n_embed,n_embed,bias=False)
    self.value = nn.Linear(n_embed,n_embed,bias=False)
    self.dropout = nn.Dropout(dropout)
    self.proj = nn.Linear(n_embed,n_embed)
    self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))

  def forward(self,x):
    B,T,C = x.shape

    q = self.query(x).view(B,T,n_head,head_dim).transpose(1,2)
    k = self.key(x).view(B,T,n_head,head_dim).transpose(1,2)
    v = self.value(x).view(B,T,n_head,head_dim).transpose(1,2)

    wei = q @ k.transpose(-1,-2) * head_dim ** - 0.5
    wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
    wei = F.softmax(wei,dim=-1)
    wei = self.dropout(wei)

    out = wei @ v

    out = out.transpose(1,2).contiguous().view(B,T,C)

    return self.dropout(self.proj(out))

class feedForward(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.ffwd = nn.Sequential(
        nn.Linear(n_embed, 4*n_embed),
        nn.ReLU(),
        nn.Linear(4*n_embed, n_embed),
        nn.Dropout(dropout)
    )

  def forward(self,x):
    return self.ffwd(x)

class block(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.ln1 = nn.LayerNorm(n_embed)
    self.ln2 = nn.LayerNorm(n_embed)
    self.sa = causualSelfAttention()
    self.ffwd = feedForward()

  def forward(self,x):
    x = x + self.sa(self.ln1(x))
    x = x + self.ffwd(self.ln2(x))

    return x

class GPT(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.token_embedding_table = nn.Embedding(block_size,n_embed)
    self.pos_embedding_table = nn.Embedding(block_size,n_embed)
    self.blocks = nn.Sequential(*[block() for _ in range(n_layer)])
    self.lnf = nn.LayerNorm(n_embed)
    self.mlp = nn.Linear(n_embed,vocab_size)

  def forward(self,idx,target = None):
    B,T = idx.shape

    tok_embed = self.token_embedding_table(idx)
    pos_embed = self.pos_embedding_table(torch.arange(T))
    x = tok_embed + pos_embed

    x = self.blocks(x)

    logits = self.mlp(self.lnf(x))

    if target is None:
      loss = None
    else:
      B,T,C = logits.shape
      logits = logits.view(B*T,C)
      target = target.view(B*T)
      loss = F.cross_entropy(logits,target)

    return logits, loss

  def generate(self,idx,max_token_length):

    for _ in range(max_token_length):
      idx_cond = idx[:,-block_size:]
      logits, loss = self(idx_cond)
      logits = logits[:,-1,:]
      prob = F.softmax(logits,dim=-1)
      id_next = torch.multinomial(prob,num_samples=1)
      idx = torch.cat((idx,id_next),dim=-1)

    return idx

def generate(self,start,max_token_size):

  for n in range(max_token_size):
    idx_cond = idx[:,-block_size:]
    logits, loss = self(idx_cond)
    logits = logits[:,-1,:]
    prob = F.softmax(logits,dim=-1)
    id_next = torch.multimodual(prob,num_sample = 1)
    idx = torch.cat((id,idx_next),dim=-1)
  return idx 
                          

model = GPT()
optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate)

for i in range(max_iter):
  if i % eval_interval == 0 or i == max_iter - 1:
    out = estimate_loss()
    print(f"iter: {i}, loss: {out}")
  x, y = get_batch()
  logit, loss = model(x,y)
  optimizer.zero_grad(set_to_none=True)
  loss.backward()
  optimizer.step()

idx = torch.tensor([[stoi['Q']]])

out = model.generate(idx,32)
print(decode(out[0].tolist()))















"""
STab — "Transformers with Stochastic Competition for Tabular Data Modelling"
(Voskou, Christoforou & Chatzis, ICML 2024 SPIGM Workshop).

Código adaptado do repositório oficial dos autores
(github.com/avoskou/Transformers-with-Stochastic-Competition-for-Tabular-Data-Modelling),
mantendo a arquitetura (embedding numérico com competição estocástica entre `cases`
embeddings lineares, blocos Transformer com unidades LWTA de `U` competidores, módulo
paralelo GlobalResnet e dropout de Monte Carlo na inferência).

Correções em relação ao código original (documentadas no relatório):
  1. `LWTA(U)` nos blocos FeedForward/GlobalResnet passava U como argumento posicional
     `inplace`, de modo que o hiperparâmetro U era ignorado (sempre U=2). Aqui: LWTA(U=U).
  2. `x_categ += offset` modificava o tensor de entrada in-place; substituído por soma
     não-destrutiva.
  3. O termo KL era agregado por um WeakSet global de classe (somaria camadas de modelos
     antigos ainda vivos no processo); aqui o KL é somado apenas nas camadas do modelo.
  4. `torch.autograd.set_detect_anomaly(True)` (ativado no import do original, ~10x mais
     lento) não é usado.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


def concrete_sample(a, temperature, eps=1e-8):
    u = torch.rand_like(a)
    g = -torch.log(-torch.log(u + eps) + eps)
    return F.softmax((a + g) / temperature, dim=-1)


class LWTA(nn.Module):
    """Local Winner-Takes-All estocástico (relaxação Gumbel-softmax)."""

    def __init__(self, U=2, T_train=0.67, T_test=0.01, return_mask=False):
        super().__init__()
        self.U, self.T_train, self.T_test, self.return_mask = U, T_train, T_test, return_mask
        self.kl_ = torch.tensor(0.0)

    def forward(self, x):
        logits = x.reshape(-1, x.size(-1) // self.U, self.U)
        mask = concrete_sample(logits, self.T_train if self.training else self.T_test)
        if self.training:  # KL(q || Uniform(U)), escala do original (/1000)
            kl = torch.sum(mask * (torch.log(mask + 1e-8) - torch.log(torch.tensor(1.0 / self.U))), 1)
            self.kl_ = kl.mean() / 1000.0
        mask_r = mask.reshape(x.shape)
        out = x * mask_r
        return (out, mask_r) if self.return_mask else out


class MCDropout(nn.Module):
    """Dropout ativo também na inferência (Monte Carlo), como no original."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, self.p, True)


class LocalLinear(nn.Module):
    def __init__(self, in_size, out_size, ftnum):
        super().__init__()
        self.w = nn.Parameter(torch.randn(ftnum, in_size, out_size))
        self.b = nn.Parameter(torch.randn(1, ftnum, out_size))

    def forward(self, x):
        return torch.bmm(x.transpose(0, 1), self.w).transpose(0, 1) + self.b


class GlobalResnet(nn.Module):
    def __init__(self, dim, total_f, dropout=0.2, U=2):
        super().__init__()
        self.ln1 = LocalLinear(dim, 1, ftnum=total_f)
        self.ln2 = nn.Linear(total_f, 4 * dim)
        self.ln3 = nn.Linear(4 * dim, dim)
        self.lwta = LWTA(U=U)
        self.norm, self.norm2 = nn.LayerNorm(total_f), nn.LayerNorm(dim)
        self.drop1, self.drop2 = MCDropout(dropout), MCDropout(dropout)

    def forward(self, x):
        x = rearrange(self.ln1(x), "b n 1 -> b n")
        x = self.ln3(self.lwta(self.ln2(self.drop1(self.norm(x)))))
        return self.drop2(self.norm2(rearrange(x, "b n -> b 1 n")))


def FeedForward(dim, mult=4, dropout=0.0, U=2):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * mult), LWTA(U=U), MCDropout(dropout),
                         nn.Linear(dim * mult, dim))


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, ftnum=10):
        super().__init__()
        inner = dim_head * heads
        self.heads, self.scale = heads, dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)
        self.dropout = MCDropout(dropout)
        self.attention_bias = nn.Parameter(torch.zeros((1, heads, ftnum, ftnum)))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))
        sim = torch.einsum("b h i d, b h j d -> b h i j", q * self.scale, k) + self.attention_bias
        attn = sim.softmax(dim=-1)
        out = torch.einsum("b h i j, b h j d -> b h i d", self.dropout(attn), v)
        return self.to_out(rearrange(out, "b h n d -> b n (h d)")), attn


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, attn_dropout, ff_dropout, ftnum, U=2):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([Attention(dim, heads, dim_head, attn_dropout, ftnum),
                           FeedForward(dim, dropout=ff_dropout, U=U),
                           GlobalResnet(dim, total_f=ftnum, U=U, dropout=ff_dropout)])
            for _ in range(depth)])

    def forward(self, x):
        for attn, ff, globres in self.layers:
            a, _ = attn(x)
            dx = globres(x)
            x = a + x
            x = ff(x) + x
            x = torch.cat([x[:, :1] + dx, x[:, 1:]], dim=1)  # agregação paralela no token CLS
        return x


class NumericalEmbedder(nn.Module):
    """Embedding numérico com competição estocástica entre `cases` embeddings lineares."""

    def __init__(self, dim, n_num, cases):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(n_num, cases))
        self.biases = nn.Parameter(torch.randn(n_num, cases))
        self.w = nn.Parameter(torch.randn(n_num, cases, dim))
        self.b = nn.Parameter(torch.randn(n_num, cases, dim))
        self.cases = cases
        self.lwta = LWTA(U=cases, return_mask=True)

    def forward(self, x):
        x = rearrange(x, "b n -> b n 1") * self.weights + self.biases
        if self.cases > 1:
            x, mask = self.lwta(x)
            b = torch.bmm(mask.transpose(0, 1), self.b).transpose(0, 1)
            x = torch.bmm(x.transpose(0, 1), self.w).transpose(0, 1)
            return x + b
        x = torch.bmm(x.transpose(0, 1), self.w).transpose(0, 1)
        return x + self.b.squeeze(-2)


class STab(nn.Module):
    def __init__(self, *, categories, num_continuous, dim=32, depth=3, heads=8, dim_head=16,
                 attn_dropout=0.1, ff_dropout=0.1, U=2, cases=8, num_special_tokens=2):
        super().__init__()
        self.n_num = num_continuous
        offs = F.pad(torch.tensor(list(categories)), (1, 0), value=num_special_tokens).cumsum(-1)[:-1]
        self.register_buffer("categories_offset", offs)
        self.categorical_embeds = nn.Embedding(sum(categories) + num_special_tokens, dim)
        self.numerical_embedder = NumericalEmbedder(dim, num_continuous, cases)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        ftnum = len(categories) + num_continuous + 1
        self.transformer = Transformer(dim, depth, heads, dim_head, attn_dropout, ff_dropout, ftnum, U)
        self.to_logits = nn.Sequential(MCDropout(ff_dropout), nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x):
        """x = [numéricas (n_num colunas, float) | categóricas (códigos inteiros)]."""
        xn, xc = x[:, :self.n_num], x[:, self.n_num:].long()
        xc = self.categorical_embeds(xc + self.categories_offset)
        xn = self.numerical_embedder(xn)
        h = torch.cat([xc, xn], dim=1)
        h = torch.cat([repeat(self.cls_token, "1 1 d -> b 1 d", b=h.shape[0]), h], dim=1)
        return self.to_logits(self.transformer(h)[:, 0])  # logit P(churn)

    def kl_loss(self):
        return sum(m.kl_ for m in self.modules() if isinstance(m, LWTA))

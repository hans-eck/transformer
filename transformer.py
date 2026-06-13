import torch
from torch.backends.mps import is_available
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json


from data.clean_data import get_raw_data


if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

with open("./data/char_to_int_dict.json", "r") as a, open("./data/int_to_char_dict.json", "r") as b:
    char_to_int_dict = json.load(a)
    int_to_char_dict = json.load(b)

def get_int_from_char(char):
    return (char_to_int_dict[char])

def get_char_from_int(x):
    return (int_to_char_dict[str(x)])

CONTEXT_LENGTH = 32


class TextDataset(Dataset):
    def __init__(self):
        self.text = get_raw_data()
        self.input_chunks = []
        self.label_chunks = []
        for i in range(0, len(self.text), CONTEXT_LENGTH):
            if (i >= len(self.text) - CONTEXT_LENGTH):
                break
            self.input_chunks.append(self.text[i:i+CONTEXT_LENGTH])
            self.label_chunks.append(self.text[i+1:i+CONTEXT_LENGTH+1])

    def __len__(self):
        return len(self.input_chunks)

    def __getitem__(self, idx):
        input = torch.tensor([get_int_from_char(char) for char in self.input_chunks[idx]])
        label = torch.tensor([get_int_from_char(char) for char in self.label_chunks[idx]])
        return [input, label]


dataset = TextDataset()
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__() 
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(CONTEXT_LENGTH, d_model)
        self.attention = TransformerBlock(d_model, 8, 4)
        self.norm_final = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # x = (batch_size, SEQUENCE_LENGTH)
        positions = torch.arange(x.shape[1]).to(device)
        # x.shape[1] = SEQUENCE_LENGTH
        # torch.arange(5) = torch.tensor([0, 1, 2, 3, 4])
        pos_embeddings = self.pos_embedding(positions)
        token_embeddings = self.embedding(x)
        attention_in = token_embeddings + pos_embeddings
        attention_out = self.attention.forward(attention_in)
        x = self.norm_final(attention_out)
        x = self.output_proj(x)

        return x
    
    def sample(self, input_sentence):
        if len(input_sentence) > 32:
            print("Input size exceeds 32. Error.")
        generated_tokens = []
        for i in range(20):
            input = torch.tensor([get_int_from_char(char) for char in input_sentence] + generated_tokens).to(device)
            input = input.unsqueeze(0)
            # add fake batch_dim
            logits = self.forward(input).squeeze(0)[-1]
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            generated_tokens.append(next_token)
        output = ""
        for token in generated_tokens:
            output += get_char_from_int(token)
        print(f"Input: {input_sentence}", flush=True)
        print(f"Output: {output}", flush=True)

        

class AttentionHead(nn.Module):
    def __init__(self, d_model, d_head):
        super().__init__()
        self.d_head = d_head
        self.q = nn.Linear(d_model, d_head)
        self.k = nn.Linear(d_model, d_head)
        self.v = nn.Linear(d_model, d_head)
        # declares mask as non trainable but still living on the gpu


    def forward(self, x):
        seq_len = x.shape[1]
        mask = torch.tril(torch.ones(seq_len, seq_len)).to(device)
        self.register_buffer('mask', mask)

        Q = self.q(x)
        # Cant call Q = self.q @ x, bc q is not a tensor but a Linear object
        K = self.k(x)

        scores = Q @ K.transpose(-2, -1) 
        # important: not just K.T, bc we have 3 dim tensors with the batch dimension!
        # we just want to transpose the last 2 dims and keep the batch dim the same
        scores = scores / (self.d_head ** 0.5)
        # normalizes the scores to have mean 0 and std 1 
        # after initialization, q and k have mean 0 and std 1, and the x that comes in 
        # also has mean 0 and std 1 due to previous layer_norm layer. Then Q and K have 
        # mean 1 and std 0 and hence Q @ K.T has mean 0 and std d_head ** 0.5, which is 
        # why we just devide by d_head ** 0.5 to bring std back to 1

        scores = scores.masked_fill(self.mask == 0, -1e9)
        scores = torch.softmax(scores, dim=-1)

        V = self.v(x) 
        out = scores @ V

        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        if (d_model % num_heads) != 0:
            print("Error: d_model must be devisible by num_heads!")
            exit()
        self.attention_heads = nn.ModuleList([AttentionHead(d_model, d_model // num_heads) for i in range (num_heads)])
        
    def forward(self, x):
        output_list = []
        # each head outputs (batch_size, CONTEXT_LENGTH, d_head)
        for head in self.attention_heads:
            output_list.append(head(x))
            # head(x) calls head.forward(x), bc head inherits this overloead from nn.Module
        out = torch.cat(output_list, dim=-1)
        return out

class TransformerModule(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mma = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        x_1 = self.mma(self.norm1(x)) + x
        x_2 = self.mlp(self.norm2(x_1)) + x_1
        return x_2 

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_modules, num_heads):
        super().__init__()
        self.transformer_modules = nn.ModuleList(
            [TransformerModule(d_model, num_heads) for i in range(num_modules)]
        )

    def forward(self, x):
        out = x
        for module in self.transformer_modules:
            out = module(out)
        return out
            
def train(net, learning_rate, num_epochs, dataloader):
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    length = len(dataloader)

    for epoch in range(num_epochs):
        loss_acc = 0 
        i = 0
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = net(x)

            loss = loss_fn(logits.transpose(1, 2), y)
            loss.backward()
            optimizer.step()

            if i % 100 == 0:
                print(f"Batch [{i}/{length}] Loss: {loss.item()}", flush=True)

            i += 1
            loss_acc += loss.item()

        print(f"\n=== Epoch {epoch} loss {loss_acc/i:.4f} ===", flush=True)

net = Transformer(64, 128).to(device)

net.sample("Hello how ar")
train(net, 0.001, 1, dataloader)
net.sample("Hello how ar")

torch.save(net.state_dict(), "weights.pt")


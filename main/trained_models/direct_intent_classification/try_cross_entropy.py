import torch
from torch import nn

embedding = torch.tensor([[0.2, -0.5, 1.0, 0.3]])
classifier = nn.Linear(in_features=4, out_features=3)
logits = classifier(embedding)
labels = torch.tensor([2], dtype=torch.long)

loss = nn.CrossEntropyLoss()(logits, labels)

optimizer = torch.optim.SGD(classifier.parameters(), lr=0.1)

optimizer.zero_grad()
loss.backward()
optimizer.step()

new_logits = classifier(embedding)
new_loss = nn.CrossEntropyLoss()(new_logits, labels)

print("Loss před aktualizací:", loss.item())
print("Loss po aktualizaci:", new_loss.item())

print("Předpovězená třída:", logits.argmax(dim=1).item())
print("Správná třída:", labels.item())
print("Loss:", loss.item())
print(logits.softmax(dim=1))
print(logits.shape)

import torch
import torch.nn as nn
import torch.nn.functional as F


class Solution:
    def train(
        self,
        model: nn.Module,
        train_data: torch.Tensor,
        val_data: torch.Tensor,
        epochs: int,
        context_length: int,
        batch_size: int,
        lr: float,
        batches_per_epoch: int = 100
    ) -> tuple[float, float]:

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0

            for _ in range(batches_per_epoch):

                start = torch.randint(
                    len(train_data) - context_length,
                    (batch_size,),
                    device=train_data.device
                )

                offsets = torch.arange(context_length, device=train_data.device)
                x = train_data[start[:, None] + offsets]
                y = train_data[start[:, None] + offsets + 1]

                # runs on data (x), gets loss with targets (y)
                logits = model(x)
                B, T, C = logits.shape
                logits_flat = logits.reshape(-1, C)
                targets_flat = y.reshape(-1)

                loss = F.cross_entropy(logits_flat, targets_flat)

                optimizer.zero_grad()   # clears prev. gradients
                loss.backward()         # calculate current gradients
                optimizer.step()        # update model weights

                total_loss += loss.item()

            avg_train_loss = total_loss / batches_per_epoch

            # Validation
            model.eval()

            with torch.no_grad():
                start = torch.randint(
                    len(val_data) - context_length,
                    (batch_size,),
                    device=val_data.device
                )

                offsets = torch.arange(context_length, device=val_data.device)
                x = val_data[start[:, None] + offsets]
                y = val_data[start[:, None] + offsets + 1]

                logits = model(x)
                B, T, C = logits.shape

                val_loss = F.cross_entropy(
                    logits.reshape(-1, C),
                    y.reshape(-1)
                )

            if epoch % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Train loss: {avg_train_loss:.4f} | "
                    f"Val loss: {val_loss.item():.4f}"
                )

        return avg_train_loss, val_loss.item()

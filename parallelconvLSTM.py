import gzip
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity
from tqdm import tqdm

class Config:
    def __init__(self):
        self.train_data_dir = ''
        self.test_data_dir = ''
        
        self.train_samples = [0, 50000]
        self.valid_samples = [50000, 60000]
        
        self.image_size = (28, 28)     
        self.input_size = (64, 64)     
        self.step_length = 0.1
        self.num_objects = [2]         
        
        self.num_frames_input = 10
        self.num_frames_output = 10
        
        self.batch_size = 32
        self.epochs = 1000
        self.lr = 1e-3
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Moving_MNIST(Dataset):
    def __init__(self, args, split):
        super(Moving_MNIST, self).__init__()
        with gzip.open(args.train_data_dir, 'rb') as f:
            self.datas = np.frombuffer(f.read(), np.uint8, offset=16)
            self.datas = self.datas.reshape(-1, *args.image_size)

        if split == 'train':
            self.datas = self.datas[args.train_samples[0]: args.train_samples[1]]
        else:
            self.datas = self.datas[args.valid_samples[0]: args.valid_samples[1]]

        self.image_size = args.image_size
        self.input_size = args.input_size
        self.step_length = args.step_length
        self.num_objects = args.num_objects

        self.num_frames_input = args.num_frames_input
        self.num_frames_output = args.num_frames_output
        self.num_frames_total = args.num_frames_input + args.num_frames_output

        print('Loaded {} {} samples'.format(self.__len__(), split))

    def _get_random_trajectory(self, seq_length):
        assert self.input_size[0] == self.input_size[1]
        assert self.image_size[0] == self.image_size[1]
        canvas_size = self.input_size[0] - self.image_size[0]
        x = random.random()
        y = random.random()
        theta = random.random() * 2 * np.pi
        v_y = np.sin(theta)
        v_x = np.cos(theta)
        start_y = np.zeros(seq_length)
        start_x = np.zeros(seq_length)
        for i in range(seq_length):
            y += v_y * self.step_length
            x += v_x * self.step_length
            if x <= 0.: x = 0.; v_x = -v_x;
            if x >= 1.: x = 1.; v_x = -v_x
            if y <= 0.: y = 0.; v_y = -v_y;
            if y >= 1.: y = 1.; v_y = -v_y
            start_y[i] = y
            start_x[i] = x
        start_y = (canvas_size * start_y).astype(np.int32)
        start_x = (canvas_size * start_x).astype(np.int32)
        return start_y, start_x

    def _generate_moving_mnist(self, num_digits=2):
        data = np.zeros((self.num_frames_total, *self.input_size), dtype=np.float32)
        for n in range(num_digits):
            start_y, start_x = self._get_random_trajectory(self.num_frames_total)
            ind = np.random.randint(0, self.__len__())
            digit_image = self.datas[ind]
            for i in range(self.num_frames_total):
                top = start_y[i]
                left = start_x[i]
                bottom = top + self.image_size[0]
                right = left + self.image_size[1]
                data[i, top:bottom, left:right] = np.maximum(data[i, top:bottom, left:right], digit_image)
        data = data[..., np.newaxis]
        return data

    def __getitem__(self, item):
        num_digits = random.choice(self.num_objects)
        images = self._generate_moving_mnist(num_digits)
        inputs = torch.from_numpy(images[:self.num_frames_input]).permute(0, 3, 1, 2).contiguous()
        targets = torch.from_numpy(images[self.num_frames_output:]).permute(0, 3, 1, 2).contiguous()
        return inputs / 255., targets / 255.

    def __len__(self):
        return self.datas.shape[0]

class Moving_MNIST_Test(Dataset):
    def __init__(self, args):
        super(Moving_MNIST_Test, self).__init__()
        self.num_frames_input = args.num_frames_input
        self.num_frames_output = args.num_frames_output
        self.num_frames_total = args.num_frames_input + args.num_frames_output
        self.dataset = np.load(args.test_data_dir)
        self.dataset = self.dataset[..., np.newaxis]
        print('Loaded {} {} samples'.format(self.__len__(), 'test'))
        
    def __getitem__(self, index):
        images =  self.dataset[:, index, ...]
        inputs = torch.from_numpy(images[:self.num_frames_input]).permute(0, 3, 1, 2).contiguous()
        targets = torch.from_numpy(images[self.num_frames_output:]).permute(0, 3, 1, 2).contiguous()
        return inputs / 255., targets / 255.

    def __len__(self):
        return len(self.dataset[1])

def g(x):
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))

def log_g(x):
    return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))

def parallel_scan_log(log_coeffs, log_values):
    a_star = torch.cumsum(log_coeffs, dim=1)
    a_star_padded = torch.cat([torch.zeros_like(a_star[:, :1]), a_star], dim=1)
    log_h0_plus_b_star = torch.logcumsumexp(log_values - a_star_padded, dim=1)
    log_h = a_star_padded + log_h0_plus_b_star
    return torch.exp(log_h[:, 1:])

class ParallelConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2

        self.conv_f = nn.Conv2d(in_channels, hidden_channels, kernel_size, padding=padding)
        self.conv_i = nn.Conv2d(in_channels, hidden_channels, kernel_size, padding=padding)
        self.conv_h = nn.Conv2d(in_channels, hidden_channels, kernel_size, padding=padding)

    def forward(self, x, h_0=None):
        B, T, C, H, W = x.shape
        if h_0 is None:
            h_0 = torch.zeros(B, 1, self.hidden_channels, H, W, device=x.device)

        x_reshaped = x.contiguous().view(B * T, C, H, W)
        out_f = self.conv_f(x_reshaped).view(B, T, self.hidden_channels, H, W)
        out_i = self.conv_i(x_reshaped).view(B, T, self.hidden_channels, H, W)
        out_h = self.conv_h(x_reshaped).view(B, T, self.hidden_channels, H, W)

        diff = F.softplus(-out_f) - F.softplus(-out_i)
        log_f = -F.softplus(diff)
        log_i = -F.softplus(-diff)

        log_h_0 = log_g(h_0)
        log_tilde_h = log_g(out_h)

        log_coeffs = log_f
        log_values = torch.cat([log_h_0, log_i + log_tilde_h], dim=1)

        h = parallel_scan_log(log_coeffs, log_values)
        return h

class ParallelConvLSTM_Model(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=64, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([
            ParallelConvLSTMCell(in_channels if i == 0 else hidden_channels, hidden_channels)
            for i in range(num_layers)
        ])
        self.predictor = nn.Conv2d(hidden_channels, in_channels, kernel_size=1)

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = layer(h)

        B, T, C, H, W = h.shape
        h_reshaped = h.contiguous().view(B * T, C, H, W)
        pred = self.predictor(h_reshaped)
        pred = torch.sigmoid(pred)
        return pred.view(B, T, x.size(2), H, W)

def compute_ssim(pred, target):
    """
    计算批次中所有帧的平均 SSIM
    pred, target: 张量形状 (B, T, C, H, W)，值域 [0, 1]
    """
    B, T, C, H, W = pred.shape
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    total_ssim = 0.0
    count = 0
    for b in range(B):
        for t in range(T):
            p_img = pred_np[b, t].squeeze()
            t_img = target_np[b, t].squeeze()
            val = calculate_ssim(t_img, p_img, data_range=1.0)
            total_ssim += val
            count += 1
    return total_ssim / count

def train_epoch(model, dataloader, optimizer, criterion, device, epoch, epochs):
    model.train()
    total_loss = 0.0
    start_time = time.time()
    
    pbar = tqdm(dataloader, desc=f"Epoch [{epoch}/{epochs}] Train", leave=False, dynamic_ncols=True)
    
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        preds = model(inputs)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()
        
        batch_loss = loss.item()
        total_loss += batch_loss * inputs.size(0)
        
        pbar.set_postfix({'MSE': f"{batch_loss:.5f}"})
        
    epoch_time = time.time() - start_time
    avg_loss = total_loss / len(dataloader.dataset)
    return avg_loss, epoch_time


def evaluate(model, dataloader, criterion, device, mode="Valid"):
    model.eval()
    total_mse = 0.0
    total_ssim = 0.0
    
    pbar = tqdm(dataloader, desc=f"{mode} Evaluation", leave=False, dynamic_ncols=True)
    
    with torch.no_grad():
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            preds = model(inputs)
            
            squared_err = (preds - targets) ** 2
            mean_err = squared_err.mean(dim=(0, 1))
            paper_mse = mean_err.sum().item() 
            
            pred_np = preds.detach().cpu().numpy()
            target_np = targets.detach().cpu().numpy()
            B, T, C, H, W = pred_np.shape
            batch_ssim = 0.0
            
            for b in range(B):
                for t in range(T):
                    batch_ssim += structural_similarity(
                        target_np[b, t].squeeze(), 
                        pred_np[b, t].squeeze(),
                        data_range=1.0
                    )
            paper_ssim = batch_ssim / (B * T)
            
            total_mse += paper_mse * inputs.size(0)
            total_ssim += paper_ssim * inputs.size(0)
            
            pbar.set_postfix({'Paper_MSE': f"{paper_mse:.2f}", 'SSIM': f"{paper_ssim:.4f}"})
            
    avg_mse = total_mse / len(dataloader.dataset)
    avg_ssim = total_ssim / len(dataloader.dataset)
    
    return avg_mse, avg_ssim

if __name__ == '__main__':
    args = Config()
    print(f"Running on device: {args.device}")

    print("Loading datasets...")
    train_dataset = Moving_MNIST(args, split='train')
    valid_dataset = Moving_MNIST(args, split='valid')
    test_dataset = Moving_MNIST_Test(args)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = ParallelConvLSTM_Model(in_channels=1, hidden_channels=64, num_layers=2).to(args.device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("===============================================")
    print("Starting training...")
    best_valid_mse = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        train_mse, epoch_time = train_epoch(model, train_loader, optimizer, criterion, args.device, epoch, args.epochs)
        
        valid_mse, valid_ssim = evaluate(model, valid_loader, criterion, args.device, mode="Valid")
        
        print(f"Epoch [{epoch:03d}/{args.epochs:03d}] "
              f"Time: {epoch_time:6.2f}s | "
              f"Train MSE: {train_mse:.5f} | "
              f"Valid MSE: {valid_mse:.5f} | "
              f"Valid SSIM: {valid_ssim:.4f}", end="")
        
        if valid_mse < best_valid_mse:
            best_valid_mse = valid_mse
            torch.save(model.state_dict(), "best_parallel_convlstm.pth")
            print("  [ * Saved Best Model * ]")
        else:
            print()

    print("\nTraining completed. Evaluating on Test Set...")
    model.load_state_dict(torch.load("best_parallel_convlstm.pth"))
    test_mse, test_ssim = evaluate(model, test_loader, criterion, args.device, mode="Test")
    
    
    print("================ Final Results ================")
    print(f"Test MSE (x10^4): {test_mse * 10000:.2f}") 
    print(f"Test SSIM:        {test_ssim:.4f}")
    print("===============================================")
import zipfile
import os

# Redefine zip_file_path and extraction_path (from cell 6peEdZ-bVURG)
zip_file_path = 'archive.zip'
extraction_path = 'anime_dataset'

# Ensure the extraction path directory exists before extraction
os.makedirs(extraction_path, exist_ok=True)

# Re-execute the zip extraction
with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
  zip_ref.extractall(extraction_path)

print(f"Zip file extracted to {extraction_path}")

# Redefine parameters and data loading components
DATA_DIR = "/content/anime_dataset"
IMAGE_SIZE = 64
BATCH_SIZE = 256
NUM_WORKERS = 4

# Redefine the transform (from cell r1bpn7udVzSz)
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,)*3, (0.5,)*3)
])

# Redefine the Dataset class (from cell AVikkro2V2c0)
class AnimeFaceDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        # Adjust path to look inside the 'images' subdirectory after re-extraction
        self.paths = glob.glob(os.path.join(root_dir, 'images', '*.jpg'))
        self.transform = transform
        print(f"Found {len(self.paths)} images in {os.path.join(root_dir, 'images')}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        img      = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img

# Redefine dataset and dataloader (from cell 8j6sHRS6V55S)
dataset    = AnimeFaceDataset(DATA_DIR, transform=transform)

# Check if the dataset is empty before creating the dataloader
if len(dataset) == 0:
    print("Error: No images found in the dataset directory. Cannot create DataLoader.")
else:
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=True
    )

    # Redefine DEVICE if necessary (from cell aHUVKfBzVhpu)
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    else:
        DEVICE = torch.device("cpu")

    # Redefine Discriminator with Dropout (from previous modification step)
    class Discriminator(nn.Module):
        def __init__(self, ndf=64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, ndf,    4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, True),
                nn.Dropout(0.2), # Added Dropout

                nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf*2), nn.LeakyReLU(0.2, True),
                nn.Dropout(0.2), # Added Dropout

                nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf*4), nn.LeakyReLU(0.2, True),
                nn.Dropout(0.2), # Added Dropout

                nn.Conv2d(ndf*4, ndf*8, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf*8), nn.LeakyReLU(0.2, True),

                nn.Conv2d(ndf*8, 1,     4, 1, 0, bias=False),
                nn.Flatten(),
                nn.Sigmoid()
            )

        def forward(self, x):
            return self.net(x)

    # Define weights_init function (from cell IBxgl4oTWmai)
    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)

    # Redefine Generator (from cell Sw8TwDYuWMD5)
    class Generator(nn.Module):
        def __init__(self, latent_dim=100, ngf=64):
            super().__init__()
            self.net = nn.Sequential(
                nn.ConvTranspose2d(latent_dim, ngf*8, 4, 1, 0, bias=False),
                nn.BatchNorm2d(ngf*8), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf*4), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf*2), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*2, ngf,   4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf),   nn.ReLU(True),
                nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),
                nn.Tanh()
            )

        def forward(self, z):
            return self.net(z)

    # Redefine netG and netD, apply weights_init (from cell _LTyDcX_WjDg and IBxgl4oTWmai)
    netG = Generator().to(DEVICE)
    netD = Discriminator().to(DEVICE)
    netG.apply(weights_init)
    netD.apply(weights_init)

    # Redefine criterion, optimizerG, optimizerD (from cell _LTyDcX_WjDg and previous modification)
    criterion = nn.BCELoss()
    lr        = 2e-4
    beta1     = 0.5
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1,0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1,0.999))

    # Redefine ckpt_dir and seed_noise (from cell z8whc5JiWpns)
    ckpt_dir = '/content/torch_checkpoints'
    os.makedirs(ckpt_dir, exist_ok=True)
    seed_noise = torch.randn(16, 100, 1,1, device=DEVICE)

    # Redefine train_step function (from cell dVVo6i0WW2Qj)
    def train_step(real):
        b_size = real.size(0)
        real_labels = torch.ones(b_size, device=DEVICE)
        fake_labels = torch.zeros(b_size, device=DEVICE)

        netD.zero_grad()
        output_real = netD(real).view(-1)
        lossD_real  = criterion(output_real, real_labels)
        noise       = torch.randn(b_size,100,1,1, device=DEVICE)
        fake        = netG(noise)
        output_fake = netD(fake.detach()).view(-1)
        lossD_fake  = criterion(output_fake, fake_labels)
        lossD       = lossD_real + lossD_fake
        lossD.backward()
        optimizerD.step()

        netG.zero_grad()
        output = netD(fake).view(-1)
        lossG  = criterion(output, real_labels)
        lossG.backward()
        optimizerG.step()

        return lossG.item(), lossD.item()

print("All necessary modules, variables, and classes redefined.")

# Now, the training loop (from cell IxxxZwQDW8DP)
num_epochs = 50 # Ensure num_epochs is set
epoch_img_dir = '/content/epoch_images_torch' # Ensure epoch_img_dir is set
os.makedirs(epoch_img_dir, exist_ok=True)


for epoch in range(1, num_epochs+1):
    lossG_list, lossD_list = [], []
    for real_imgs in dataloader:
        real_imgs = real_imgs.to(DEVICE)
        g_loss, d_loss = train_step(real_imgs)
        lossG_list.append(g_loss); lossD_list.append(d_loss)

    if epoch % 5 == 0:
        torch.save(netG.state_dict(), f"{ckpt_dir}/netG_epoch{epoch}.pth")
        torch.save(netD.state_dict(), f"{ckpt_dir}/netD_epoch{epoch}.pth")

    with torch.no_grad():
        fake = netG(seed_noise).cpu()
    grid = make_grid((fake+1)/2, nrow=4)
    save_image(grid, os.path.join(epoch_img_dir, f"epoch_{epoch:03d}.png"))

    plt.figure(figsize=(4,4))
    plt.axis('off')
    plt.title(f"Epoch {epoch}")
    plt.imshow(grid.permute(1,2,0))
    plt.show()

    print(f"Epoch {epoch:02d} | G loss: {sum(lossG_list)/len(lossG_list):.4f} | D loss: {sum(lossD_list)/len(lossD_list):.4f}")

    # Colab Python cell: compute Inception Score (IS) for images in a folder
# Usage: change IMG_DIR to your generated images folder (already: /content/gan_output/gen_images)

import os, glob, math, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import inception_v3
from tqdm import tqdm

# -------- SETTINGS --------
IMG_DIR = "/content/generated_evaluation_images_torch"   # folder with your generated images
BATCH_SIZE = 32                              # increase to 64 if memory allows
SPLITS = 10                                  # number of splits for IS variance estimate
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# --------------------------

# 1) load Inception v3 (pretrained)
# Check if inception_v3 weights are available offline, otherwise download
try:
    inc = inception_v3(pretrained=True, aux_logits=True).to(DEVICE)
except Exception as e:
    print(f"Could not load pretrained Inception v3: {e}")
    print("Attempting download with trust_weights=True")
    inc = inception_vception_v3(weights='DEFAULT', aux_logits=True).to(DEVICE)


inc.eval()

# 2) preprocessing used for Inception
preprocess = transforms.Compose([
    transforms.Resize((299,299)),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225))
])

# 3) helper to get softmax predictions for all images
def get_preds(img_paths, batch_size=BATCH_SIZE):
    preds = []
    n = len(img_paths)
    for i in tqdm(range(0, n, batch_size), desc="Computing preds"):
        batch_paths = img_paths[i:i+batch_size]
        imgs = []
        for p in batch_paths:
            try:
                im = Image.open(p).convert('RGB')
                imgs.append(preprocess(im))
            except Exception as e:
                # skip broken images but warn
                print(f"Warning: could not open {p}: {e}")
        if len(imgs) == 0:
            continue
        x = torch.stack(imgs).to(DEVICE)
        with torch.no_grad():
            logits = inc(x)                       # shape (B, 1000)
            probs = F.softmax(logits, dim=1).cpu().numpy()
        preds.append(probs)
    if len(preds) == 0:
        raise RuntimeError("No valid images found or all loads failed.")
    return np.concatenate(preds, axis=0) # Fixed concatenation

# 4) calculate Inception Score
def inception_score(preds, splits=SPLITS):
    # preds: (N, 1000) numpy array of softmax predictions
    N = preds.shape[0]
    # Compute the mean over images (p_i)
    p_y = np.mean(preds, axis=0) # shape (1000,)
    # Compute the KL divergence between p(y|x_i) and p(y) for each image
    # KL(p(y|x_i) || p(y)) = sum(p(y|x_i) * log(p(y|x_i) / p(y)))
    # E[KL] = E[sum(p(y|x_i) * (log(p(y|x_i)) - log(p(y))))]
    #       = sum(E[p(y|x_i) * log(p(y|x_i))]) - sum(E[p(y|x_i)]) * log(p(y))
    #       = H(p(y)) - E[H(p(y|x))]
    # where H(p(y)) is entropy of average distribution, E[H(p(y|x))] is expected entropy of conditional distribution

    scores = []
    for i in range(splits):
        part = preds[i * N // splits: (i + 1) * N // splits, :]
        kl = part * (np.log(part) - np.log(p_y)) # broadcast p_y
        kl = np.sum(kl, axis=1) # sum over classes
        kl = np.mean(kl) # mean over images in the split
        scores.append(np.exp(kl)) # Inception Score is exp(E[KL])

    return np.mean(scores), np.std(scores) # mean and std of scores from splits


# --- Main execution ---
print(f"Calculating Inception Score for images in {IMG_DIR}")

# Get list of image paths
img_paths = glob.glob(os.path.join(IMG_DIR, '*.png')) # Look for .png files
print(f"Found {len(img_paths)} images.")

if len(img_paths) == 0:
    print("No images found in the specified directory. Cannot calculate IS.")
else:
    # Get predictions from Inception model
    all_preds = get_preds(img_paths)

    # Calculate and print Inception Score
    mean_is, std_is = inception_score(all_preds)
    print(f"\nInception Score: {mean_is:.4f} ± {std_is:.4f}")

import os
import glob

# Define directory paths
# The real images are inside the 'images' subdirectory after extraction
real_image_dir = os.path.join(DATA_DIR, 'images')
generated_image_dir = '/content/generated_evaluation_images_torch' # This was defined in the previous subtask

print(f"Real image directory: {real_image_dir}")
print(f"Generated image directory: {generated_image_dir}")

# Verify that directories exist
if not os.path.exists(real_image_dir):
    print(f"Error: Real image directory not found at {real_image_dir}")
if not os.path.exists(generated_image_dir):
    print(f"Error: Generated image directory not found at {generated_image_dir}")

# Check if images exist in the directories
# Use glob to find jpg files in the real image directory
real_image_paths = glob.glob(os.path.join(real_image_dir, '*.jpg'))
# Use glob to find png files in the generated image directory
generated_image_paths = glob.glob(os.path.join(generated_image_dir, '*.png'))

print(f"Found {len(real_image_paths)} real images.")
print(f"Found {len(generated_image_paths)} generated images.")

# Ensure both directories have images
if len(real_image_paths) == 0:
    print("Error: No real images found in the specified directory.")
if len(generated_image_paths) == 0:
    print("Error: No generated images found in the specified directory.")
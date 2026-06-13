# 1. How models are loaded
grep -r "def.*build\|def.*load\|def.*create" /home/ubuntu/vjepa2/vjepa2/models/*.py 2>/dev/null | head -10

# 2. Hub loading (V-JEPA 2 often uses hub)
cat /home/ubuntu/vjepa2/vjepa2/hub/__init__.py 2>/dev/null || ls /home/ubuntu/vjepa2/vjepa2/hub/

# 3. What's in the serve classifier best.pt (shows the architecture used)
python3 -c "
import torch
ckpt = torch.load('/home/ubuntu/vjepa2/runs/serve_v2/best.pt', map_location='cpu')
print('Keys:', list(ckpt.keys()))
if 'args' in ckpt: print('Args:', ckpt['args'])
if 'model_name' in ckpt: print('Model:', ckpt['model_name'])
" 2>/dev/null

# 4. Check if there's a pretrained encoder weight file
find /home/ubuntu/vjepa2 -name "*.pt" -o -name "*.pth" | grep -v "prolens\|runs\|serve" | head -10

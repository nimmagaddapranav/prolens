# Check models directory
ls /home/ubuntu/vjepa2/models/
# Check if there's a hub or loading function
grep -r "def.*load\|def.*build\|vit_large_rope" /home/ubuntu/vjepa2/models/*.py 2>/dev/null | head -10
# Check hub
grep -r "def.*load\|def.*build\|vit_large" /home/ubuntu/vjepa2/hub/*.py 2>/dev/null | head -10
# Check what the serve classifier used
find /home/ubuntu/vjepa2/prolens -name "*.py" -exec grep -l "encoder\|vjepa\|AttentiveClassifier\|vit_large" {} \; 2>/dev/null

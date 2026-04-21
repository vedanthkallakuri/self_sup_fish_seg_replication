import os
import re
import shutil
 

# Input and output directories
input_dir = 'datasets/Combined/test/masks'
output_dirs = {
    'deepfish': 'datasets/Combined/test/masks/deepfish',
    'seagrass': 'datasets/Combined/test/masks/seagrass',
    'yvos': 'datasets/Combined/test/masks/yvos'
}

# Create output folders
for path in output_dirs.values():
    os.makedirs(path, exist_ok=True)

# Regex patterns
pattern_deepfish  = re.compile(r"^(.+)_f0*(\d+)\.(?:jpg|png)$")
pattern_seagrass  = re.compile(r"^(.+)_(\d{6})\.(?:jpg|png)$$")
pattern_yvos      = re.compile(r"^(.+)_(\d{5})\.(?:jpg|png)$$")

# Iterate through files
for fname in os.listdir(input_dir):
    src_path = os.path.join(input_dir, fname)

    # Skip non-image files
    if not re.search(r"\.(jpg|png)$", fname, re.IGNORECASE):
        continue

    # Match dataset type
    if pattern_deepfish.match(fname):
        target = output_dirs['deepfish']
    elif pattern_seagrass.match(fname):
        target = output_dirs['seagrass']
    elif pattern_yvos.match(fname):
        target = output_dirs['yvos']
    else:
        print(f"Unrecognized format: {fname}")
        continue

    # Copy file
    dst_path = os.path.join(target, fname)
    shutil.copy2(src_path, dst_path)
    print(f"Copied {fname} to {target}")

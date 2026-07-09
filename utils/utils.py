import os
import re

def create_exp_folder(base_dir="./run/train"):
    os.makedirs(base_dir, exist_ok=True)
    max_exp_num = 0
    if os.path.exists(base_dir):
        for folder_name in os.listdir(base_dir):
            match = re.match(r"exp(\d+)", folder_name)
            if match:
                num = int(match.group(1))
                if num > max_exp_num:
                    max_exp_num = num
                    
    new_exp_num = max_exp_num + 1
    exp_name = f"exp{new_exp_num}"
    exp_folder = os.path.join(base_dir, exp_name)
    weights_folder = os.path.join(exp_folder, "weights")
    
    os.makedirs(weights_folder, exist_ok=True)
    return exp_folder, weights_folder

if __name__ == "__main__":
    create_exp_folder()
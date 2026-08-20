import lightgbm as lgb
import matplotlib.pyplot as plt

# Load trained model
booster = lgb.Booster(model_file="models/lightgbm/lightgbm_model.txt")

# Get total number of trees
num_trees = booster.num_trees()

# Plot the last tree
last_tree_index = num_trees - 1
lgb.plot_tree(
    booster,
    tree_index=last_tree_index,
    figsize=(20, 10),
    show_info=['split_gain', 'internal_value', 'internal_count', 'leaf_count']
)

# Save or show
plt.title(f"LightGBM Tree {last_tree_index}")
plt.tight_layout()
plt.savefig(f"models/lightgbm/lightgbm_tree_{last_tree_index}.png")
plt.show()

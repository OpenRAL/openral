# A class of objects a prompt names (issue #418); wire form of core.ObjectQuery.
# Never geometry the kernel uses: the Layer-2 object tracker keeps it as a
# standing query for the life of its goal and grounds every instance.

# Open-vocabulary label, e.g. "orange".
string label
# "one" | "all". "one" still tracks every match; the policy chooses.
string count
# "target" | "destination" | "context" (core.ObjectRole).
string role
# Gripper joint name, a hint for the policy/reasoner only. Empty = none.
string hand
# CONFIRMED instances that resolve the query (>= 1; exactly 1 for count "one").
uint32 min_instances
# Other names for the class, sent with label to an open-vocabulary locator (#418).
string[] synonyms
# Optional search hint; seeds prompts only. `seed.geometry[]` MUST be empty.
bool seed_valid
PlaceRegion seed
# Optional box (the voxel grid's base frame) the class is looked for in: the tracker crops
# its locator to it; nothing else reads it. `locate_region.geometry[]` MUST be empty.
# Additive: an older producer's message decodes as "none".
bool locate_region_valid
PlaceRegion locate_region

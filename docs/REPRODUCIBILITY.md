# Reproducibility Notes

## Reference Identity

The final manuscript full-model row corresponds to experiment group
`search_protorfr_seed3407_hd/hpc_layers_2`, run name `hd3407_hpc_layers_2`.
Its final saved log is `hd3407_hpc_layers_2_20261110-1158.log` and its final
checkpoint is `models/hd3407_hpc_layers_2/domain6_sam_vit_b.pth`.

The source trainer is
`train_no_prompt_frozen_dual-p_official_augflow_balanced_hetero_ggrad_regionbound_protorfr_srpo.py`.
The saved experiment metadata records trainer SHA256
`d0433269ad6d3d6ab6cde1df079be5ef112acd4bf581f720ab6d4b2784a3a721`.
At packaging time the current source hash is
`86b0a23ec6bc0867e9eacb650e430b87588d651d20e46a9eedb6d3623c2545cc`.
These differ: this is a package of the currently available implementation, not
a byte-for-byte historical source snapshot. Historical metric values are traced
to saved logs; model compatibility is checked separately by strict weight loading.
No claim of an exact retraining result is made from source hash identity.
The older offline-replay `exp_010` is not this experiment.

## Protocol Details

- The first site trains all parameters. Sites 2-6 train the encoder neck and
  everything in the prompt namespace. The decoder/backbone are frozen after
  site 1, not from the beginning of training.
- Learning rate is fixed: the inherited scheduler arguments do not activate
  a scheduler. Site 1 explicitly sets the learning rate to 5e-5.
- RFR stores one LIB-amplitude/MAB-phase prototype pair per historical site.
  Prototypes accumulate during the first training epoch only. Online replay
  uses at most eight current examples per stream and retains current labels.
- The frequency cutoff is a circular radius of 0.25 cycles/pixel, not 25% of
  Fourier coefficients. Prototype-derived descriptors guide HPC directly.
- HPC has two propagation layers per graph and one independently parameterized
  graph at each site-specific prompted block. Historical node inputs detach.
- GPH changes only the regional shared-prompt gradients. `enable_srpo` is the
  internal compatibility field corresponding to public `enable_gph`.
- Evaluation uses predicted coarse contours; no GT mask is used for routing.
  The inherited evaluator samples GT-derived interaction bookkeeping, but the
  decoder ignores those points/boxes and receives empty sparse/zero dense prompts.
- DSC/IoU and distance metrics follow the original implementation. Per-site
  scores are unweighted means of batch means; site means are averaged for FA.
  HD95 and ASD use original image pixel units. The original batch size is 64.
- FWT is the mean upper-triangular score without subtracting a random baseline.
  BWT averages every lower-triangular difference against its diagonal reference.
  See `compute_cl_metrics`; these definitions differ from some CL implementations.
- Original patient partitions and historical dependency snapshots are not
  included. Exact reproduction requires the original splits, initialization
  weights and compatible numerical environment, not just a matching seed.
- The reference logs show 19/21/17/17/11/6 executed epochs at Sites A-F, with
  selected epochs 14/16/12/12/6/1. Fifty is an upper limit, not an executed count.

## Changes for the Standalone Release

The release copies selected implementation files rather than importing the
parent research workspace. Manual changes are confined to the release folder:

1. Move the trainer into `rpg/engine.py` and update local dependency imports.
2. Remove a hardcoded physical GPU assignment; respect `CUDA_VISIBLE_DEVICES`.
3. Replace machine-specific data/checkpoint paths with relative defaults.
4. Accept explicit argument lists and a usable multi-value site-order argument.
5. Add the manuscript-facing `--enable_gph` alias without changing tensor names.
6. Add JSON configuration, a training launcher, and strict checkpoint evaluation.
7. Resolve relative manifest entries and correctly handle image-to-label test
   manifests in the copied loader. Absolute historical manifests still work.

Model tensor names and the core RFR/HPC/GPH mathematics are preserved. The release
does not contain patient data, original split manifests, manuscript PDF, training
logs, pretrained initialization, or trained model tensors. The Apache-2.0 license
and required upstream source files are retained. `results/source_manifest.json`
records file hashes for the source copies and the packaged release.

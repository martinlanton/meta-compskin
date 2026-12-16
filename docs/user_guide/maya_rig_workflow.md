# Maya rig workflow

This guide explains what the compressor produces and how to think about it, so you
can bring the result into your own Maya rig and your own pipeline. It does not
prescribe a specific tool or node setup. Every studio wires rigs differently, and the
data is simple enough that once the principles are clear, you can adapt them to
whatever you already have.

If you only want to see the result in Maya, skip to
[section 4.1](#41-the-built-in-builder): `build_skinned_rig` builds joints, skin
cluster and a one-shape-per-frame animation on the selected head in one call.
[Section 4.2](#42-one-call-from-maya) goes further and runs export, compression
and build from a single call inside Maya.

You do not need to know the maths behind the paper. You do need to be comfortable
with skin clusters, joints, blendshape weights, and the idea of a matrix as
"a transform". If you have not read the [Overview](../concepts/overview.md), start
there; if you still need to get the blendshapes out of Maya, see
[Preparing data](preparing_data.md).

---

## 1. The big picture

A blendshape rig stores, for every shape, a position offset for every vertex. That is
accurate but heavy: with 250 shapes and 6000 vertices, that is 1.5 million offsets.

The compressor replaces that with a **skinned mesh driven by a small set of joints**
(100 by default). Instead of "when *jawOpen* is at 100%, move each of these 6000
vertices by this much", the data now says "when *jawOpen* is at 100%, move each of
these 100 joints by this much", and the skin weights spread that joint motion back onto
the vertices.

```
 animator      your rig logic      shape values         joint transforms       skin cluster
 controls  ──►  (unchanged)   ──►  one number per  ──►  one matrix per   ──►  weights from  ──►  deformed head
                                   blendshape           joint                 the compressor
```

The only part of your rig that changes is the deformer. Everything upstream of the
shape values (controls, drivers, corrective logic, in-betweens) stays exactly as it is.
Everything downstream is a plain skin cluster, which is what game pipelines already
know how to export and run.

The result is an approximation. The compressor reports two numbers when it finishes:
the mean error and the maximum error across all shapes. For a typical head those are
well under a tenth of a millimetre on average and a few millimetres at worst. Look at
those numbers before you build anything: they tell you how close the skinned result
will be to the original targets.

---

## 2. What is in the output

The compressor writes a single `.npz` file (a NumPy archive). It contains five arrays.
The letters below are used throughout this repository:

| Letter | Meaning |
|--------|---------|
| `N` | number of vertices in the head mesh |
| `S` | number of blendshapes |
| `P` | number of joints (the paper calls them *bones*) |
| `K` | maximum number of joints influencing one vertex (8 by default) |

| Key | Size | What it is, in rigging terms |
|-----|------|------------------------------|
| `rest` | `N × 3` | The neutral head, one position per vertex, **centred on the origin** (see section 3.5). Same vertex order as the mesh you gave the compressor. |
| `quads` | `F × 4` | Face list of the neutral head. Only there so the file is self-contained. |
| `weights` | `N × P` | Skin weights. Row *i* is vertex *i*, column *j* is joint *j*. Each row adds up to 1 and has at most `K` non-zero values. This is exactly a skin cluster weight map. |
| `restXform` | `P × 3 × 4` | Where the joints sit in the neutral pose. Identity matrices unless you supplied your own joint placement. Cosmetic only (see section 3.1). |
| `shapeXform` | `3S × 4P` | The joint motion for every shape. One `3 × 4` block per (shape, joint) pair. About 90% of the blocks are all zeros. This is the heart of the data (see section 3.3). |

Alongside it you will usually have a `shape_names.json`: an ordered list of the
blendshape names. **The order matters.** Shape number 0 in `shapeXform` is the first
name in that list, and so on. If you have no such file, the order is the order in
which the shapes were given to the compressor.

If you want to see how the file is read and used, the reference implementation is
`AnimationFrameGenerator` in `src/metacompskin/animation_generator.py`. It is short
and does nothing more than what this guide describes.

---

## 3. The concepts you need

### 3.1 The joints are virtual, not anatomical

The compressor invents the joints. It does not know what a jaw or a cheek is. It
places influence where it best reproduces the shapes, so a joint may cover the left
side of the mouth and part of the nose at the same time. Do not expect them to line up
with a conventional facial skeleton, and do not try to rename or merge them into one.

Two consequences for your rig:

- **Joint position does not affect the deformation.** In the maths, every joint's rest
  transform is the identity. You may place the joints anywhere you like for display
  purposes; a common choice is the weighted average position of the vertices each
  joint influences, so the joint sits over the region it drives. If you supplied your
  own joint matrices to the compressor they are echoed back in `restXform`, and you
  can place the joints there. Either way, the skin cluster's bind pose takes care of
  the difference (see section 3.5).
- **Unless you supplied the joints, in which case position decides who drives what.**
  With your own joint matrices the compressor only lets a vertex be weighted to its
  nearest joints along the surface (see [Custom joints](compressing.md#custom-joints)),
  so each joint covers the region around it and can double as a tweaker: put the
  solved motion on the tweaker control's parent and let the animator offset the
  control on top.
- **The joints are independent.** Keep them in a flat hierarchy, all children of one
  root. Parenting one virtual joint under another changes what its local transform
  means and will break the result. A single root above all of them is fine, and is
  the usual way to attach the face to the rest of the character.

### 3.2 The skin weights are ordinary skin weights

`weights` is a regular linear blend skinning weight map: non-negative, normalised per
vertex, at most `K` influences. Apply it to a skin cluster as-is, with the joints in
the same order as the columns.

Do not touch them afterwards. The weights were solved together with the joint motion;
smoothing, pruning, re-normalising or painting them in Maya will move the result away
from the original shapes. If the weights need to change, change the inputs and run the
compressor again.

The mesh you bind must have the **same vertex order** as the mesh that was compressed.
Vertex count alone is not enough; a re-imported or re-topologised head with the same
count but a different order will deform as noise.

### 3.3 Each shape is a small motion of each joint

`shapeXform` is a grid of `3 × 4` blocks, one per (shape, joint). The block for shape
*k* and joint *j* is the **delta transform** `N[k, j]`: how joint *j* moves when shape
*k* is at 100% and nothing else is active. Think of it as a pose, stored per joint, per
shape.

To pull out one block: rows `3k` to `3k + 2`, columns `4j` to `4j + 3`.

About 90% of these blocks are exactly zero. A brow shape moves the two or three joints
around the brow and leaves the other 37 alone. That sparsity is the whole point of the
method: it is what makes it cheap to evaluate at runtime, and it is worth preserving
in your implementation (skip the zero blocks rather than multiplying by zero).

### 3.4 The mixing rule: joint transforms are added, not chained

This is the one rule to remember. For each joint *j*, at any frame:

```
M[j] = Identity + c[0] * N[0, j] + c[1] * N[1, j] + ... + c[S-1] * N[S-1, j]
```

where `c[k]` is the current value of shape *k* (what your rig would have fed into a
blendshape node). `M[j]` is the transform the joint must have at that frame.

This is the same arithmetic as blendshapes, applied to matrices instead of vertex
positions: a weighted sum of deltas on top of a neutral. Because of that:

- Shape values combine exactly the way they did before. The effect of several shapes
  at once is the sum of their individual effects, and the order in which you add
  them does not matter.
- Values outside 0 to 1 work the same way they would on a blendshape (overshoot,
  negative values).
- In-betweens and correctives are just more shapes. If your rig logic turns a control
  into "*jawOpen* 0.7, *jawOpen_50* 0.3, *jawOpen_lipsTogether* 0.2", those three
  values go straight into the sum. The compressor treated each of them as its own
  target.

It also means you are never *composing* rotations. You do not multiply the jaw's
rotation by the lip's rotation. You add the matrix deltas together, then hand the
result to the joint.

### 3.5 The transforms are not rigid

The deltas are built from linearised rotations plus translations. Adding two such
deltas does not give a clean rotation: the resulting `M[j]` will contain a small amount
of scale and shear. This is expected, and it is what the compressor optimised for.

A Maya **transform** can hold that: with translate, rotate, scale and shear set, it
reproduces an arbitrary affine matrix exactly. A Maya **joint** cannot. Although a
joint inherits the shear attributes, its matrix is built as scale, rotate, translate
only (`[S][RO][R][JO][IS][T]` in the node documentation) and the shear is ignored.
`xform -matrix` drops it silently too, and so does setting the matrix through the
API on a joint. The clean way around it is to key the affine matrix on a plain
transform directly above each joint and leave the joint at the identity: the joint's
*world* matrix then carries the shear, and the skin cluster only ever looks at world
matrices. That is what `build_skinned_rig` does (section 4.1).

Any pipeline that **assumes joints are rigid** (rotation and translation only, or
rotation and uniform scale) will drop the scale and shear and introduce error. How
much depends on the shapes; large jaw motion is the usual place it shows. If your
target pipeline has that restriction, test it early on the shapes with the biggest
motion, and read the compression error report knowing that this restriction adds to
it.

Many animation systems key **translate, rotate and scale only**: they compose the
same matrices Maya does, so shear can come out of a parent's scale, but there is
no shear channel to key. For those, `build_skinned_rig(..., shear=False)` keys on
every keyed frame the translate, rotate and per-axis scale closest to the exact
matrix, and nothing else, so the scene plays what such a system plays. Simply
dropping the shear from Maya's own split of the matrix is worse: it is not the
closest matrix without shear. `metacompskin.skin_measures.shear_free_loss` gives,
per shape, how far the skin moves between the two (see
[Evaluating results](evaluating_results.md#weights-and-keys)); the compressor's
rotation penalty keeps it small.

Do not "fix" the transforms by orthonormalising them or converting them to
quaternions. That silently discards part of the data.

### 3.6 Rest pose and coordinate space

The compressor centres the head before solving: it subtracts the average vertex
position, so `rest` sits on the world origin. All the transforms in `shapeXform` act on
those centred coordinates, and the joints' neutral transform is the identity at the
origin.

Your production head almost certainly does not sit on the origin. There are two clean
ways to reconcile this:

1. **Move the mesh to the centred position** when building the rig (vertices equal to
   `rest`). Simple, good for verification scenes, awkward for production.
2. **Keep the mesh where it is and account for the offset in the joints.** Let `c` be
   the offset between your mesh and `rest` (the average vertex position of your mesh,
   if the mesh is otherwise identical). Then what the skin cluster must apply for joint
   *j* is

   ```
   Skin[j] = Translate(c) · M[j] · Translate(-c)
   ```

   In words: bring the vertex to the centred space, apply the joint transform, bring
   it back. A Maya skin cluster applies `worldMatrix[j] · bindPreMatrix[j]`, so the
   joint's world matrix at any frame must be

   ```
   World[j] = Translate(c) · M[j] · Translate(-c) · Bind[j]
   ```

   where `Bind[j]` is the joint's world matrix at bind time (whatever position you
   chose in section 3.1). With the mesh at the origin and the joints at the identity,
   this collapses to `World[j] = M[j]`.

The same idea handles a face that is parented under a moving head joint: the face
deforms in its bind space, then follows the head. That is the normal behaviour of any
skinned mesh, and nothing about this data changes it.

Watch the matrix convention. The formulas above are written column-vector style, as in
the Python code in this repository. Maya's API and `multMatrix` node use row vectors,
which reverses the multiplication order and transposes each matrix. Getting this wrong
produces a rig that looks almost right, then drifts as shapes are combined.

### 3.7 Units and topology

The output is in whatever units the input meshes were in. The compressor does not
rescale. If the shapes were exported from a Maya scene in centimetres, the transforms
are in centimetres.

The data is tied to one topology and one shape set. Adding or removing a shape, or
changing the mesh, means running the compressor again. There is no incremental update.

---

## 4. Putting it in a rig: the general recipe

These steps are deliberately tool-agnostic. Whether you do them by hand, with a script,
or through your studio's rig builder, the sequence and the checks are the same.

1. **Read the file.** Load the five arrays and the shape names. Confirm that `N`
   matches your mesh's vertex count and that the vertex order is the one the
   compressor saw.

2. **Create the joints.** `P` joints, flat under one root, at rest. Choose their
   display positions (section 3.1). Zero joint orient. Leave rotate order at its
   default and turn off segment scale compensation, so the matrix you feed in later is
   what the joint actually has. Because a joint drops shear (section 3.5), give each
   joint a plain transform as its parent and drive that transform instead; the joint
   itself stays at the identity.

3. **Bind the mesh.** Create a skin cluster with those joints, classic linear
   skinning, maximum influences `K`. Set the weights from the `weights` array, joint
   order matching the columns. Do not let Maya normalise, smooth or prune them.

4. **Expose the shape values.** You need one numeric input per blendshape, named after
   the entries in `shape_names.json`. This is the seam between your existing rig and
   the new deformer. If your rig already drives a blendshape node, the weights it
   sends to that node are exactly these values; redirect them here and disable or
   delete the blendshape node so the mesh is not deformed twice.

5. **Drive the joints.** For every joint, at every frame, compute `M[j]` with the
   mixing rule (section 3.4), apply the rest-pose offset (section 3.6), and set the
   driver transform's translate, rotate, scale and shear from the resulting matrix.
   Two common ways to do this:

   - **Live in the graph.** Per joint, a weighted-sum-of-matrices node (Maya's
     `wtAddMatrix` does precisely `Σ weight[i] · matrix[i]`), with the identity at
     weight 1 and each non-zero delta block connected to its shape value, followed by
     the offset multiplication and a matrix decomposition into the joint channels. The
     rig then evaluates interactively and animators see the result as they work.
   - **Baked.** A script that, for each frame of a shot, reads the shape values,
     evaluates the sum, and keys the joints. Simpler to write, no evaluation cost,
     but the rig is not interactive and every shot has to be baked.

   Most game pipelines end up baking joint animation anyway before export, so a live
   setup that is then baked with Maya's *Bake Simulation* is a natural combination.
   Make sure the bake includes scale and shear channels, not only translate and rotate.

6. **Validate.** Set one shape to 1.0, everything else to 0, and compare the deformed
   mesh to the original target. Do this for every shape, or at least for the large
   ones (jaw, mouth, cheeks). The differences you see should be in line with the
   error numbers the compressor printed. If one shape is completely wrong while the
   others are fine, the shape order is off by one somewhere. If everything is
   slightly wrong in a way that grows as shapes combine, the matrix convention or the
   rest-pose offset is wrong.

7. **Hand off.** What the next stage needs is the mesh, the joints with their bind
   pose, the skin weights, and either the per-shape delta blocks (if the engine
   evaluates the mixing rule itself) or the baked joint animation (if it does not).
   The shape-value attributes and the driver network are Maya-side scaffolding and
   can be dropped once baked. The original blendshape node should not be exported.

### 4.1 The built-in builder

`metacompskin.maya_rig_builder.build_skinned_rig` runs steps 1 to 3 and the
"baked" variant of step 5 for you. It needs only numpy inside Maya (install the
package into `mayapy` as described in
[Installation](../getting_started/installation.md#inside-autodesk-maya)). With the
neutral head selected in the scene:

```python
import numpy as np
from metacompskin.maya_rig_builder import build_skinned_rig

names = list(np.load("D:/exports/head.npz")["shape_names"])  # from the exporter
rig = build_skinned_rig("D:/exports/head_compressed.npz", shape_names=names)
```

What it does:

- **Duplicates the selected mesh** and skins the duplicate. The original, and any
  blendShape node on it, is left untouched so you can compare the two side by side.
  Pass `duplicate_mesh=False` to skin the selected mesh itself instead; that is only
  allowed on a mesh without deformers, and the call aborts before creating anything
  if it finds a blendShape, skin cluster or any other deformer, so the face is never
  deformed twice. Either way the mesh must be the neutral pose of the mesh that was
  compressed, with the same vertex order; the builder checks that and refuses
  anything else.
- **Creates `P` joints** under one root joint. If you gave the compressor your own
  joint matrices they are used as-is from `restXform`. Otherwise each joint is placed,
  with identity orientation, at the weight-averaged position of the vertices it
  influences, so it sits over the region it drives (section 3.1). Each joint sits
  under a driver transform named `<joint>_driver` that carries the animation, for the
  reason given in section 3.5; `driver_transforms=False` keys the joints themselves
  instead (below). If the compressor was given your rig's joints through the
  exporter, the joints take your rig's joint names, which the compressed file
  stores; otherwise they are numbered (`compskin_joint_000`, ...). See
  `joint_names` below.
- **Binds** a classic linear skin cluster, maximum influences `K`, weight
  normalisation off, and writes the `weights` array verbatim.
- **Keys one blendshape per frame**: frame 0 is the neutral pose, frame `k + 1` is
  shape `k` at 100%. Tangents are stepped, so scrubbing never blends two shapes. The
  root gets a keyed `currentShape` enum attribute that shows the shape name in the
  channel box; pass `shape_names` (the exporter writes them into the model file) or
  accept the `shape_000` placeholders. Three keyword arguments change this layout to
  match another pipeline (below).
- **Sets the timeline** to cover every shape (`0 .. S` by default) and returns the
  node names (`rig.mesh`, `rig.root`, `rig.joints`, `rig.drivers`,
  `rig.skin_cluster`).

**Frame layout and interpolation.** Pipelines lay shape sequences out
differently. A common one goes back to the neutral pose between shapes and
leaves a blended frame between every two keys, which shows how the skin, and
here the joints, move into each shape and out of it. Three keyword arguments
reproduce such layouts:

```python
rig = build_skinned_rig(
    "D:/exports/head_compressed.npz",
    shape_names=names,
    frame_step=2,  # a key every second frame, one in-between frame
    interpolation="spline",  # blend on the frames in between
    return_to_neutral=True,  # neutral, shape 1, neutral, shape 2, ..., neutral
)
```

This keys the neutral pose on frame 0, shape 1 on frame 2, the neutral pose on
frame 4, shape 2 on frame 6, and so on, ending on the neutral pose, with spline
blends on the odd frames.

| Argument | Default | What it does |
|----------|---------|--------------|
| `frame_step` | 1 | Step from one keyed pose to the next, as in a Python slice: 1 keys every frame, 2 leaves one in-between frame between keys. Must be at least 1. The neutral pose is always on frame 0. |
| `return_to_neutral` | `False` | Key the neutral pose again after every shape and at the end. |
| `interpolation` | `"step"` | Tangents of the joint keys: `"step"` holds each pose until the next; `"linear"`, `"spline"`, `"clamped"`, `"plateau"`, `"auto"` or `"flat"` blend between them. |
| `shear` | `True` | Key the exact matrices, shear included, or (`False`) their closest translate, rotate and scale only (section 3.5). |
| `joint_names` | `"stored"` | `"stored"`: the names the compressed file stores, which are your rig's joint names when you exported joints (each joint's own name, without path or namespace; a synthetic root is `compskin_root_influence`), and numbered joints when the file stores none. `"numbered"`: numbered joints whatever the file stores, for instance to build in the scene that still holds the rig's own joints. Or a list, one name per joint in the order of the weight columns, a synthetic root (`root_joint="new"`) last. The joints take those names and their drivers `<name>_driver`, so every scene built from the same file has the same joints, whatever `name` is; scripts that review or compare results can find them by name. The names must be plain Maya node names (no namespace or path), each used once, and not already in the scene: the call stops before creating anything otherwise. |
| `driver_transforms` | `True` | Key a driver transform above each joint. `False` leaves the drivers out: each joint sits directly under the root and carries its own keys, as most game rigs do. A joint cannot hold shear (section 3.5), so this needs `shear=False`; the joints then play the closest translate, rotate and scale of each matrix. `rig.drivers` lists the joints themselves. |

`shape_frames(n_shapes, frame_step, return_to_neutral)` lists the frame of each
shape for scripts that need it. With any interpolation but `"step"`, every
frame between two poses is keyed too, with the exact blend of the two poses'
matrices, so each frame shows a true mix of the shapes; with `"step"` those
frames hold the previous pose. Key your original blendShape weights with the
same layout to compare them.

The mesh may sit anywhere in the scene; the builder folds its world matrix and the
centring offset (section 3.6) into the joint animation. Scrub the timeline with the
original head next to the duplicate: every frame should match the corresponding
target up to the error the compressor reported. To attach the result to a
character, parent the root joint where the head joint would go; to play a shot
instead of one shape per frame, compute `M[j]` per frame with the mixing rule and key
the drivers (`rig.drivers`), or wire the live network from step 5.

### 4.2 One call from Maya

`metacompskin.maya_pipeline.compress_and_build_rig` chains the exporter
([Preparing data](preparing_data.md)), the compressor and the builder from
section 4.1 without leaving Maya. Select the head (or select nothing if it is the
only mesh in the scene) and run:

```python
from metacompskin.maya_pipeline import compress_and_build_rig

result = compress_and_build_rig(python_executable="D:/envs/compskin/python.exe")
print(result.model_path, result.compressed_path, result.rig.joints)
```

What happens:

1. The mesh's blendShape node is captured with `MayaBlendshapeExporter` and written
   to `<output_dir>/<mesh>.npz`. Pass `joints=[...]` to export joint rest matrices
   too; the compressor then uses them (section 3.1). Pass `mesh=` to name the head
   explicitly.
2. `python -m metacompskin` runs in a subprocess with the interpreter you name. Maya's
   own Python has no PyTorch, so this has to be a separate environment. Set the
   `METACOMPSKIN_PYTHON` environment variable once and you can omit the argument; with
   neither, the pipeline looks for one itself (see `python_executable` below).
   The package directory loaded in Maya is put on that subprocess's `PYTHONPATH`, so
   `metacompskin` only needs PyTorch, numpy and scipy over there. Compression runs on
   CUDA whenever that interpreter's torch sees a GPU. The call blocks until it is
   done and streams the solver's progress to the script editor; expect minutes on a
   GPU and hours on CPU at the default 10 000 iterations.
3. `build_skinned_rig` builds the rig on a duplicate of the same mesh, with the
   blendShape envelope switched off for the duration so the duplicate is taken in the
   neutral pose. Your original mesh, its blendShape node and its current weights are
   left as they were. The new joints are numbered: your own joints, whose names the
   compressed file stores, are in the same scene. Build again from that file in
   another scene to get joints named like yours.

Every argument is optional except, in practice, the interpreter. In the order
they matter to a rigger:

| Argument | Default | What it does |
|----------|---------|--------------|
| `python_executable` | `METACOMPSKIN_PYTHON` environment variable, else auto-detected | Path to a Python that has PyTorch installed, for example `D:/envs/compskin/python.exe` or `/opt/envs/compskin/bin/python`. Maya's own Python cannot do the compression. If you set the environment variable once before starting Maya, you can omit this. With neither, the pipeline probes likely interpreters (a `.venv` beside the package, `python` on PATH, conda, pyenv and virtualenvwrapper environments) for one that imports torch, prefers one that sees a GPU, and prints which it picked. That search takes a few seconds per environment, so once you know the answer put it in the variable. |
| `mesh` | the selection, or the only mesh in the scene | Name of the head to process. Give it when the selection is empty and the scene has several meshes, or when you want to be explicit. |
| `iterations` | 10 000 | How long the solver works, per phase. 600 gives a rough preview in about a minute on a GPU; the default gives production quality and takes minutes on a GPU or hours on CPU. |
| `output_dir` | `compskin` beside the scene file | Folder for the two files the run leaves behind: `<mesh>.npz` (the exported shapes) and `<mesh>_compressed.npz` (the result). An unsaved scene falls back to a temporary folder. |
| `number_of_bones` | 100 | How many virtual joints the head gets. Fewer means cheaper at runtime but less accurate; the error climbs steeply below about 20. |
| `max_influences` | 8 | How many joints may drive one vertex. Match what your engine's skinning supports (4 is common on mobile); fewer influences means a less smooth weight map. Must be smaller than the number of joints. |
| `joints` | none | Names of existing joints whose rest positions should be exported with the shapes. When given, the compressor uses that many joints, placed where yours are, so the result lines up with your skeleton. |
| `use_joint_matrices` | `True` | Only matters together with `joints`. Set to `False` to export the joint positions but let the compressor place its own joints instead. |
| `use_joint_hierarchy` | `False` | Only matters together with `joints`. Set to `True` to solve the motion through the scene hierarchy of those joints, so a child joint (a lip tweaker under the jaw) moves with its parent and stores only what it adds. Off by default: on the rigs tested it did not make joints more local and cost a little accuracy. The built rig is the same either way: its joints are keyed with their complete motion. |
| `weight_init` | `"distance"` with `joints`, `"noise"` without | Where the skin weights start. With `joints`, each vertex starts on its nearest joints and the parts of the head no shape moves start on the root, which is what makes the joints usable as tweakers. `"noise"` is the original random start. |
| `total_nnz_B_rt` | 6000 | The sparsity budget: how many non-zero motion values the whole result may contain. Larger fits better and compresses less. It cannot exceed 6 × shapes × joints, so with only a handful of shapes give a smaller number. |
| `alpha` | 10 | Smoothness of the skin weights. Lower it if the result looks blurred or loses wrinkles; raise it if the weight map looks speckled. |
| `power` | 2 | Which error the solver minimises. 2 minimises the average error; 12 minimises the worst error at the cost of smoothness and needs more iterations and joints. |
| `init_weight` | 0.001 | Size of the random starting values. Rarely worth touching. |
| `name` | `compskin` | Prefix for every node the build creates (`compskin_root`, `compskin_joint_000`, `compskin_skinned`, `compskin_skinCluster`). Change it to build several results side by side. |
| `frame_step` | 1 | Step from one keyed pose to the next in the rig's animation: 1 keys every frame, 2 leaves one in-between frame (section 4.1). |
| `return_to_neutral` | `False` | Key the neutral pose after every shape, so the animation goes neutral, shape, neutral, next shape (section 4.1). |
| `interpolation` | `step` | Tangents of the rig's joint keys: `step` holds each pose, `spline` (or another Maya tangent type) blends between them (section 4.1). |

The compressor settings are the same as those of `CompressedSkinningSolver` itself
([Compressing](compressing.md#settings)). Leaving one out means the compressor's
own default is used.

The call returns a `PipelineResult` with `source_mesh`, `model_path`,
`compressed_path` and `rig` (the nodes that were built, see section 4.1). Keep the
two files: you can rebuild the rig from `compressed_path` later with
`build_skinned_rig` without compressing again, or evaluate the result outside Maya
([Evaluating results](evaluating_results.md)).

A typical preview run, then a production run, then a run that reuses the
character's own joints:

```python
compress_and_build_rig(python_executable="D:/envs/compskin/python.exe", iterations=600)
compress_and_build_rig(python_executable="D:/envs/compskin/python.exe", name="final")
compress_and_build_rig(
    python_executable="D:/envs/compskin/python.exe",
    joints=["jaw_JNT", "cheek_L_JNT", "cheek_R_JNT"],
    name="onRig",
)
```

---

## 5. Common pitfalls

| Symptom | Likely cause |
|---------|--------------|
| Mesh explodes into noise as soon as a shape is turned on | Vertex order differs from the compressed mesh, or the weight columns are not in joint order. |
| Every shape is slightly wrong, error grows when shapes are combined | Matrix convention (row vs column) or the rest-pose offset `c` is wrong. |
| One shape produces a different expression than its name | Shape order does not match `shape_names.json`. |
| Shapes look right individually but the face doubles up | The original blendshape node is still active on the same mesh. |
| Result is close but visibly stiff on big motions | Scale and shear were discarded somewhere: the matrix was set on a joint instead of a transform above it (section 3.5), channels not connected, a bake missing channels, or a rigid-only importer. |
| Result was good, then degraded after a rigger "cleaned up" the skin | Weights were smoothed, pruned or re-normalised after binding. Reload them from the file. |
| Face deforms around the wrong point when the head is parented | Root of the virtual joints does not match the mesh's bind space, or a virtual joint was parented under another one. |
| Numbers in the file look like a different scale than the scene | Unit mismatch between the exported shapes and the current scene. |

---

## 6. Questions riggers usually ask

**Can I add my own joints (eyes, jaw) alongside these?**
Yes, as long as they are separate influences with their own weights and the virtual
joints keep their weights unchanged. The compressor's weights are a complete partition
of unity on their own, so any extra influence has to take its share from them, which
means re-solving. The cleaner approach is to give the compressor only the shapes you
want it to handle and keep the rest of the rig as it was.

**Can I edit a shape after compression?**
Not directly. The joint deltas for one shape depend on the weights, and the weights
depend on all shapes. Edit the target, rerun the compressor, and rebuild.

**Do I have to use all 100 joints?**
The joint count is a compression setting, not a property of your mesh. Fewer joints
mean a smaller runtime cost and a larger error; the report from the compressor tells
you where you landed. Change it there, not by deleting joints in Maya.

**How does this relate to the joint-based facial rigs I already know?**
Superficially it is the same thing: joints, skin weights, joint animation. The
difference is that the joint animation is derived from blendshape values by a fixed
linear rule, and the joint world matrices carry scale and shear. You are not
animating the joints; your shape values are.

**What if my engine only supports rigid joints?**
Test the big shapes early (section 3.5). If the error is unacceptable, the fix is on
the engine side (a skinning path that accepts full affine matrices) rather than in the
data; the paper is explicit that this is a requirement of the method.

---

## 7. Where to look next

- [Data formats](../concepts/data_formats.md): the exact layout of every array,
  for whoever writes the importer.
- [Pipeline integration](pipeline_integration.md): the same recipe written for
  an engine or runtime programmer, with the formulas in full.
- [Compressing](compressing.md#custom-joints): how to supply your own joint
  placement to the compressor so that `restXform` matches your rig.
- `src/metacompskin/animation_generator.py`: the reference implementation of the
  mixing rule and the skinning, in plain NumPy. If your implementation disagrees
  with it, your implementation is wrong.
- The paper, Section 3 and Equation 7
  (`paper/compressed_skinning_for_facial_blendshapes.md`): the formal version of
  section 3.4 above. [From blendshapes to skinning](../concepts/blendshapes_to_skinning.md)
  walks through it.
- `src/metacompskin/maya_rig_builder.py`: the built-in builder from section 4.1.
  It shows the file being read in Maya end to end, including the weight upload
  through the API and the bind-pose compensation. `examples/example_maya_rig_build.py`
  is the shortest way to run it.

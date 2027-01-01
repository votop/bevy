# wgpu-core 31.0.1, with our changes

The crate as published on crates.io, then one commit for each change of ours. It goes away with the version of wgpu that no longer needs them: read the list again at each update.

Who builds on this Bevy takes it with one more line, or has the crate of crates.io, which works and is slower:

```toml
[patch.crates-io]
wgpu-core = { git = "https://github.com/votop/bevy", tag = "<the tag of the other lines>" }
```

| Change | Why | How to know it can go |
|---|---|---|
| The tables of a tracker are kept for the next one (`TrackerPool`) | They have an entry for each buffer and each texture of the device, and each command encoder and each compute pass made some anew: on a device with 9,000 textures and 40 encoders a frame, 1.4 s of processor in each second | wgpu keeps them, or has trackers that do not grow with the device |
| A bind group is gone over once a pass | One that holds the thousand textures of bindless materials was gone over each time it was set, hundreds of times a pass | the same; wgpu has an open issue for a part of it (8510) |

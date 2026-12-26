"""Verified ControlNet and IP-Adapter model catalog (SD 1.5, SDXL, Flux)."""

from __future__ import annotations

CONTROLNET_CATALOG: dict[str, dict[str, list[str]]] = {
    "SDXL": {
        "ControlNet Union SDXL Pro Max": [
            "https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/resolve/main/diffusion_pytorch_model_promax.safetensors controlnet-union-sdxl-promax.safetensors",
        ],
        "ControlNet Union SDXL 1.0": [
            "https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/resolve/main/diffusion_pytorch_model.safetensors controlnet-union-sdxl-1.0.safetensors",
        ],
        "InstantID (ControlNet + IP-Adapter)": [
            "https://huggingface.co/InstantX/InstantID/resolve/main/ip-adapter.bin ip-adapter_instant_id_sdxl.bin",
            "https://huggingface.co/InstantX/InstantID/resolve/main/ControlNetModel/diffusion_pytorch_model.safetensors control_instant_id_sdxl.safetensors",
        ],
        "Diffusers XL Canny Mid": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/diffusers_xl_canny_mid.safetensors diffusers_xl_canny_mid.safetensors",
        ],
        "Diffusers XL Depth Mid": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/diffusers_xl_depth_mid.safetensors diffusers_xl_depth_mid.safetensors",
        ],
        "Kohya Controllite XL Canny": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/kohya_controllllite_xl_canny.safetensors kohya_controllllite_xl_canny.safetensors",
        ],
        "Kohya Controllite XL Canny Anime": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/kohya_controllllite_xl_canny_anime.safetensors kohya_controllllite_xl_canny_anime.safetensors",
        ],
        "Kohya Controllite XL Depth": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/kohya_controllllite_xl_depth.safetensors kohya_controllllite_xl_depth.safetensors",
        ],
        "Kohya Controllite XL Depth Anime": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/kohya_controllllite_xl_depth_anime.safetensors kohya_controllllite_xl_depth_anime.safetensors",
        ],
        "Kohya Controllite XL OpenPose Anime V2": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/kohya_controllllite_xl_openpose_anime_v2.safetensors kohya_controllllite_xl_openpose_anime_v2.safetensors",
        ],
        "Kohya Controllite XL Scribble Anime": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/kohya_controllllite_xl_scribble_anime.safetensors kohya_controllllite_xl_scribble_anime.safetensors",
        ],
        "Kohya Controllite XL Blur Anime": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/kohya_controllllite_xl_blur_anime.safetensors kohya_controllllite_xl_blur_anime.safetensors",
        ],
        "T2I Adapter XL Canny": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/t2i-adapter_xl_canny.safetensors t2i-adapter_xl_canny.safetensors",
        ],
        "T2I Adapter XL OpenPose": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/t2i-adapter_xl_openpose.safetensors t2i-adapter_xl_openpose.safetensors",
        ],
        "T2I Adapter XL Sketch": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/t2i-adapter_xl_sketch.safetensors t2i-adapter_xl_sketch.safetensors",
        ],
        "T2I Adapter Diffusers XL Depth Zoe": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/t2i-adapter_diffusers_xl_depth_zoe.safetensors t2i-adapter_diffusers_xl_depth_zoe.safetensors",
        ],
        "T2I Adapter Diffusers XL Lineart": [
            "https://huggingface.co/lllyasviel/sd_control_collection/resolve/main/t2i-adapter_diffusers_xl_lineart.safetensors t2i-adapter_diffusers_xl_lineart.safetensors",
        ],
        "IP-Adapter SDXL": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter_sdxl.safetensors ip-adapter_sdxl.safetensors",
        ],
        "IP-Adapter SDXL ViT-H": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter_sdxl_vit-h.safetensors ip-adapter_sdxl_vit-h.safetensors",
        ],
        "IP-Adapter Plus SDXL ViT-H": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors ip-adapter-plus_sdxl_vit-h.safetensors",
        ],
        "IP-Adapter Plus Face SDXL ViT-H": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus-face_sdxl_vit-h.safetensors ip-adapter-plus-face_sdxl_vit-h.safetensors",
        ],
        "NoobAI IP-Adapter SDXL": [
            "https://huggingface.co/subby2006/noob-ipa/resolve/main/noobIPAMARK1_mark1.safetensors noobIPAMARK1_mark1.safetensors",
        ],
    },
    "Flux": {
        "FLUX.1-dev ControlNet Union Pro 2.0": [
            "https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0/resolve/main/diffusion_pytorch_model.safetensors flux_controlnet_union_pro_2.0.safetensors",
        ],
        "InstantX FLUX.1-dev ControlNet Union": [
            "https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Union/resolve/main/diffusion_pytorch_model.safetensors flux_controlnet_union_instantx.safetensors",
        ],
    },
    "SD 1.5": {
        "OpenPose": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_openpose_fp16.safetensors openpose.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_openpose_fp16.yaml openpose.yaml",
        ],
        "Canny": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_canny_fp16.safetensors canny.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_canny_fp16.yaml canny.yaml",
        ],
        "Depth": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11f1p_sd15_depth_fp16.safetensors depth.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11f1p_sd15_depth_fp16.yaml depth.yaml",
        ],
        "Lineart": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_lineart_fp16.safetensors lineart.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_lineart_fp16.yaml lineart.yaml",
        ],
        "Lineart Anime": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15s2_lineart_anime_fp16.safetensors lineart_anime.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15s2_lineart_anime_fp16.yaml lineart_anime.yaml",
        ],
        "Inpaint": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_inpaint_fp16.safetensors inpaint.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_inpaint_fp16.yaml inpaint.yaml",
        ],
        "SoftEdge": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_softedge_fp16.safetensors softedge.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_softedge_fp16.yaml softedge.yaml",
        ],
        "Tile": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11f1e_sd15_tile_fp16.safetensors tile.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11f1e_sd15_tile_fp16.yaml tile.yaml",
        ],
        "Scribble": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_scribble_fp16.safetensors scribble.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_scribble_fp16.yaml scribble.yaml",
        ],
        "NormalBae": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_normalbae_fp16.safetensors normalbae.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_normalbae_fp16.yaml normalbae.yaml",
        ],
        "MLSD": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_mlsd_fp16.safetensors mlsd.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_mlsd_fp16.yaml mlsd.yaml",
        ],
        "Seg": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11p_sd15_seg_fp16.safetensors seg.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11p_sd15_seg_fp16.yaml seg.yaml",
        ],
        "Shuffle": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11e_sd15_shuffle_fp16.safetensors shuffle.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11e_sd15_shuffle_fp16.yaml shuffle.yaml",
        ],
        "IP2P": [
            "https://huggingface.co/ckpt/ControlNet-v1-1/resolve/main/control_v11e_sd15_ip2p_fp16.safetensors ip2p.safetensors",
            "https://huggingface.co/ckpt/ControlNet-v1-1/raw/main/control_v11e_sd15_ip2p_fp16.yaml ip2p.yaml",
        ],
        "IP-Adapter 1.5": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter_sd15.safetensors ip-adapter_sd15.safetensors",
        ],
        "IP-Adapter Plus 1.5": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-plus_sd15.safetensors ip-adapter-plus_sd15.safetensors",
        ],
        "IP-Adapter Plus Face 1.5": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-plus-face_sd15.safetensors ip-adapter-plus-face_sd15.safetensors",
        ],
        "IP-Adapter Full Face 1.5": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-full-face_sd15.safetensors ip-adapter-full-face_sd15.safetensors",
        ],
    },
}

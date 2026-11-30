#!/bin/bash
# PSNR/SSIM/LPIPS, MR, FVD and input PSNR from the saved frames, then the pooled cells of H.19, H.20, I.23, I.24.
# Needs the frames of encoder_attack.sh and denoising.sh. FVD of a --smoke run covers few clips and is not stable.
source "$(dirname "$0")/_common.sh"
E="$PY $DRV/evaluation"; NM=$MAN/manifest_clear_btb.json; WM=$MAN/manifest_waymo_all_full.json
export WAYMO_GT=lidar
NA="clean=ndcv_frames_clear/clean noise=nnz_frames_clear/noise_control clip=natk_frames_clear/clip_attacked
  vae=natk_frames_clear/vae_attacked both=nbot_frames_clear/both_attacked
  clean_den=ndcv_frames_clear/clip_attack_both_defence_clean_N_1_sigma_0_1_denoiser noise_den=nnzd_frames_clear/noise_control_N_1_sigma_0_1_denoiser
  clip_den=ndcv_frames_clear/clip_attack_both_defence_attacked_N_1_sigma_0_1_denoiser vae_den=ndcv_frames_clear/vae_attack_both_defence_attacked_N_1_sigma_0_1_denoiser
  both_den=ndf_frames_clear/both_attacked_N_1_sigma_0_1_denoiser"
WA="clean=wall_atk_frames/clean noise=wall_noise_frames/noise_control clip=wall_atk_frames/clip_attacked
  vae=wall_atk_frames/vae_attacked both=wall_frames/both_attacked clean_den=wall_frames/both_clean_N_1_sigma_0_1_denoiser
  noise_den=noisedef_frames/noise_control_N_1_sigma_0_1_denoiser clip_den=wall_defcv_frames/clip_attack_both_defence_attacked_N_1_sigma_0_1_denoiser
  vae_den=wall_defcv_frames/vae_attack_both_defence_attacked_N_1_sigma_0_1_denoiser both_den=wall_frames/both_attacked_N_1_sigma_0_1_denoiser"
run mkdir -p $OUT/rescore $OUT/results
# PSNR / SSIM / LPIPS (single-threaded, as the paper's rescoring)
for kv in $NA; do for s in $(starts nusc); do
  OMP_NUM_THREADS=1 run $E/score_pixels.py --ds nusc --store $OUT/nusc_results/${kv#*=} --start $s --limit $(lim) --out $OUT/rescore/nusc_${kv%%=*}_s0.json; done; done
for kv in $WA; do for s in $(starts waymo); do
  OMP_NUM_THREADS=1 run $E/score_pixels.py --ds waymo --store $OUT/waymo_results/${kv#*=} --start $s --limit $(lim) --out $OUT/rescore/waymo_${kv%%=*}_s0.json; done; done
# MR (generated over real motion) and dynamic degree
for f in natk nnz nbot nmm ndf nnzd ndcv; do
  run $E/score_motion.py --frames_dir $OUT/nusc_results/${f}_frames_clear --clip_manifest $NM --nuscenes_root $NUSC --clips $(clips $NM nusc) --out $OUT/results/nmotion_${f}_s0.json; done
for sv in wall_frames:motion_wall_frames_full wall_atk_frames:motion_wall_atk_frames_full wall_noise_frames:motion_noise_full \
          wall_minmax_frames:motion_mm_s0 wall_defcv_frames:motion_dcv_s0; do
  run $E/score_motion.py --frames_dir $OUT/waymo_results/${sv%%:*} --clip_manifest $WM --nuscenes_root $WAYMO --clips $(clips $WM waymo) --out $OUT/results/${sv#*:}.json; done
run $E/score_motion.py --frames_dir $OUT/waymo_results/noisedef_frames --clip_manifest $WM --nuscenes_root $WAYMO --clips $(day_clips $WM) --out $OUT/results/motion_noisedef_s0.json
# FVD (24 predicted frames, I3D)
nfvd() { run $E/score_fvd.py --frames_dir $OUT/nusc_results/$2 --arm $3 --clip_manifest $NM --nuscenes_root $NUSC --drop_frame0 --out $OUT/results/nfvd24_$1.json; }
nfvd clean_959 natk_frames_clear clean; nfvd clip_959 natk_frames_clear clip_attacked; nfvd vae_959 natk_frames_clear vae_attacked
nfvd noise_959 nnz_frames_clear noise_control; nfvd both_959 nbot_frames_clear both_attacked; nfvd minmax nmm_frames_clear both_attacked
nfvd def_noise_959 ndf_frames_clear both_attacked_N_1_sigma_0_1; nfvd def_denoiser_959 ndf_frames_clear both_attacked_N_1_sigma_0_1_denoiser
nfvd clean_def ndcv_frames_clear clip_attack_both_defence_clean_N_1_sigma_0_1_denoiser
nfvd clip_def ndcv_frames_clear clip_attack_both_defence_attacked_N_1_sigma_0_1_denoiser
nfvd vae_def ndcv_frames_clear vae_attack_both_defence_attacked_N_1_sigma_0_1_denoiser
nfvd noise_def_denoiser nnzd_frames_clear noise_control_N_1_sigma_0_1_denoiser
wfvd() { run $E/score_fvd.py --frames_dir $OUT/waymo_results/$2 --arm $3 --clip_manifest $WM --nuscenes_root $WAYMO --condition day --drop_frame0 --out $OUT/results/fvd24_$1.json; }
for a in clean both_attacked both_attacked_N_1_sigma_0_1 both_attacked_N_1_sigma_0_1_denoiser both_clean_N_1_sigma_0_1 both_clean_N_1_sigma_0_1_denoiser; do wfvd $a wall_frames $a; done
wfvd clip_attacked wall_atk_frames clip_attacked; wfvd vae_attacked wall_atk_frames vae_attacked; wfvd minmax wall_minmax_frames both_attacked
wfvd noise wall_noise_frames noise_control; wfvd noise_def_denoiser noisedef_frames noise_control_N_1_sigma_0_1_denoiser
for e in clip vae; do wfvd ${e}_def_noise wall_defcv_frames ${e}_attack_both_defence_attacked_N_1_sigma_0_1
                      wfvd ${e}_def_denoiser wall_defcv_frames ${e}_attack_both_defence_attacked_N_1_sigma_0_1_denoiser; done
# input PSNR (the perturbed conditioning frame against the clean one)
run $E/score_input_psnr.py --nuscenes_root $NUSC --clip_manifest $NM --clips $(clips $NM nusc) --out $OUT/results/ipsnr_nusc_s0.json
run $E/score_input_psnr.py --nuscenes_root $WAYMO --clip_manifest $WM --clips $(clips $WM waymo) --out $OUT/results/ipsnr_waymo_s0.json
# pooled table cells
for s in pool_recall_nuscenes pool_denoised_nuscenes pool_waymo pool_fvd_mr_nuscenes pool_input_psnr_noise_rows nuscenes_cities; do run $E/$s.py; done
for ds in nusc waymo; do run $E/pool_pixels.py $ds; done

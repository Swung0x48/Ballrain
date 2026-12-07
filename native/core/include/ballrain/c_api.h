// C ABI for Python ctypes / zero-copy pinned buffer integration (ballrain_vecenv shared library).
#pragma once

#include <stdint.h>

#if defined(_WIN32)
#  if defined(BALLRAIN_BUILD_DLL)
#    define BR_API __declspec(dllexport)
#  else
#    define BR_API __declspec(dllimport)
#  endif
#else
#  define BR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Thread-local last error string from any failed call returning < 0 or NULL.
BR_API const char *br_last_error(void);

// -------------------- FeatureExtractor C API --------------------
BR_API void *br_fx_create(const char *feat_json, int32_t level);
BR_API void br_fx_destroy(void *fx);
BR_API int32_t br_fx_size(void *fx);
BR_API int32_t br_fx_offset(void *fx, const char *block_name);
BR_API int32_t br_fx_reset_episode(void *fx, int32_t respawn);
BR_API int32_t br_fx_enable_pickups(void *fx, int32_t level, const char *placements_dir);
BR_API int32_t br_fx_set_conformal(
    void *fx,
    const double *tri_a, const double *tri_b, const double *tri_c, const int64_t *tri_owner, uint64_t n_tris,
    const double *rail_a, const double *rail_b, const double *rail_c, const int64_t *rail_owner, uint64_t n_rails,
    const double *edge_s0, const double *edge_s1, uint64_t n_edges,
    uint64_t key);
BR_API int32_t br_fx_merge_level_stream(void *fx, const uint8_t *lvl_bytes, uint64_t len);
BR_API int32_t br_fx_update_obs(void *fx, const uint8_t *obs_bytes, uint64_t len);
BR_API int32_t br_fx_compute(void *fx, float *obs_out, uint64_t obs_out_len,
                             int32_t own_cam_quarter, int32_t collect_invisible);

// -------------------- SHM Slot Channel C API --------------------
BR_API void *br_shm_create(const char *map_name, uint32_t num_slots, uint32_t slot_stride);
BR_API void br_shm_destroy(void *map);
BR_API int32_t br_shm_slot_name(void *map, uint32_t slot_idx, char *buf, uint32_t buf_cap);
BR_API void *br_shm_channel_open(void *map, uint32_t slot_idx);
BR_API void br_shm_channel_close(void *chan);
BR_API int32_t br_shm_channel_wait_hello(void *chan, double timeout_s,
                                         uint32_t *mod_state_out, uint32_t *frames_done_out);
BR_API int32_t br_shm_channel_wait_obs(void *chan, double timeout_s,
                                       uint8_t *buf, uint32_t buf_cap, uint32_t *len_out);
BR_API int32_t br_shm_channel_send_act(void *chan, const float *deltas, const uint32_t *keys,
                                       uint32_t n_frames, uint32_t repeat, uint64_t stop_mask,
                                       uint16_t flags, uint32_t obs_mask);

// -------------------- VecEnvPool C API --------------------
BR_API void *br_vecenv_create(const char *cfg_json);
BR_API void br_vecenv_destroy(void *pool);
BR_API int32_t br_vecenv_n_envs(void *pool);
BR_API int32_t br_vecenv_obs_size(void *pool);
BR_API int32_t br_vecenv_shm_active(void *pool);
BR_API int32_t br_vecenv_shm_name(void *pool, char *buf, uint32_t buf_cap);
BR_API int32_t br_vecenv_set_conformal(
    void *pool,
    const double *tri_a, const double *tri_b, const double *tri_c, const int64_t *tri_owner, uint64_t n_tris,
    const double *rail_a, const double *rail_b, const double *rail_c, const int64_t *rail_owner, uint64_t n_rails,
    const double *edge_s0, const double *edge_s1, uint64_t n_edges,
    uint64_t key);
BR_API int32_t br_vecenv_set_start_frames(void *pool, const int64_t *frames, uint64_t n_frames);
BR_API int32_t br_vecenv_set_curriculum(void *pool, const char *curriculum_json);
BR_API int32_t br_vecenv_set_version(void *pool, int32_t version);
BR_API int32_t br_vecenv_reset(void *pool, float *obs_out, int32_t *sector_out, int32_t *ball_type_out,
                                 int64_t *frames_out, uint8_t *ok_out, uint8_t *new_proc_out, int32_t relaunch);
BR_API int32_t br_vecenv_reset_ex(void *pool, float *obs_out, int32_t *sector_out, int32_t *ball_type_out,
                                    int64_t *frames_out, uint8_t *ok_out, uint8_t *new_proc_out, int64_t *ep_id_out,
                                    int32_t relaunch);
BR_API int32_t br_vecenv_step(void *pool, const int32_t *actions,
                              float *obs_out, float *trunc_obs_out, float *rew_out,
                              uint8_t *term_out, uint8_t *trunc_out, float *sr_out, float *s_out,
                              int32_t *sector_out, int32_t *ball_type_out, int64_t *frames_out,
                              double *ep_ret_out, int32_t *ep_steps_out,
                              uint8_t *ep_end_out, uint8_t *new_proc_out);
BR_API int32_t br_vecenv_step_ex(void *pool, const int32_t *actions,
                                 float *obs_out, float *trunc_obs_out, float *rew_out,
                                 uint8_t *term_out, uint8_t *trunc_out, float *sr_out, float *s_out,
                                 int32_t *sector_out, int32_t *ball_type_out, int64_t *frames_out,
                                 double *ep_ret_out, int32_t *ep_steps_out,
                                 uint8_t *ep_end_out, uint8_t *new_proc_out,
                                 int64_t *ep_id_out, uint8_t *past_cp_out, int64_t *step_frames_out);
BR_API int32_t br_vecenv_async_start(void *pool, int32_t relaunch);
BR_API int32_t br_vecenv_async_poll(void *pool, int32_t min_ready, int32_t coalesce_us, int32_t timeout_ms,
                                      int32_t *slot_ids_out, uint8_t *has_step_out, uint8_t *has_obs_out,
                                      float *obs_out, float *trunc_obs_out, float *rew_out,
                                      uint8_t *term_out, uint8_t *trunc_out, float *sr_out, float *s_out,
                                      int32_t *sector_out, int32_t *ball_type_out, int64_t *frames_out,
                                      double *ep_ret_out, int32_t *ep_steps_out,
                                      uint8_t *ep_end_out, uint8_t *new_proc_out,
                                      int64_t *ep_id_out, int64_t *next_ep_id_out,
                                      uint8_t *past_cp_out, int64_t *step_frames_out);
BR_API int32_t br_vecenv_async_submit(void *pool, int32_t count, const int32_t *slot_ids, const int32_t *actions);
BR_API const char *br_vecenv_drain_events(void *pool, uint32_t *len_out);
BR_API void br_vecenv_close(void *pool);

#ifdef __cplusplus
}
#endif

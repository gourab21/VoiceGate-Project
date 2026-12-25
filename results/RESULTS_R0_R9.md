# Main numbers of runs R0 to R9

Every number is read from the named `metrics.json` with the given key. Key syntax: `["a"]["b"]` is `m["a"]["b"]`;
`[k=v,...]` selects the row of a list whose fields match. The label says if a quantity is measured, simulated or assumed; the
README of each run explains it. Rates are for seed 0.

## R0_reproduction

Reruns of E3, E4 and timing_stress compared row by row with the released runs.

| quantity | value | label | file | key |
|---|---|---|---|---|
| E3 rerun: trial rows that differ from the released run | 0 | measured | `results/R0_reproduction/metrics.json` | `["E3"]["rows_differing_all_gates"]` |
| E3 rerun: trial rows compared | 113,400 | measured | `results/R0_reproduction/metrics.json` | `["E3"]["rows_new"]` |
| E4 rerun: trial rows that differ from the released run | 0 | measured | `results/R0_reproduction/metrics.json` | `["E4"]["rows_differing_all_gates"]` |
| E4 rerun: trial rows compared | 302,400 | measured | `results/R0_reproduction/metrics.json` | `["E4"]["rows_new"]` |
| timing_stress rerun: differing values | 0 | measured | `results/R0_reproduction/metrics.json` | `["timing_stress"]["n_differences"]` |
| VoiceGate T2 attack success (E3 rerun) | 1.62% | measured scores, simulated delay | `results/R0_reproduction/metrics.json` | `["expected_values_check"]["voicegate_T2_attack"][0]` |
| VoiceGate T3 attack success (E3 rerun) | 0.018% | measured scores, simulated delay | `results/R0_reproduction/metrics.json` | `["expected_values_check"]["voicegate_T3_attack"][0]` |
| Owner success, all tiers (E3 rerun) | 88.48% | measured scores, simulated delay | `results/R0_reproduction/metrics.json` | `["expected_values_check"]["voicegate_owner_all"][0]` |
| Owner success, T3 (E3 rerun) | 72.29% | measured scores, simulated delay | `results/R0_reproduction/metrics.json` | `["expected_values_check"]["voicegate_owner_T3"][0]` |
| Challenges per task (E3 rerun) | 0.941 | measured scores, simulated delay | `results/R0_reproduction/metrics.json` | `["expected_values_check"]["challenges_per_task"][0]` |
| 0 s clone reply, T3, all cloners | 22.88% | measured scores, assumed delay | `results/R0_reproduction/metrics.json` | `["expected_values_check"]["delay0_T3_all_cloners"][0]` |
| AD-0 T2 | 52.14% | measured | `results/R0_reproduction/metrics.json` | `["expected_values_check"]["ad0_T2"][0]` |
| AD-0 T3 | 20.00% | measured | `results/R0_reproduction/metrics.json` | `["expected_values_check"]["ad0_T3"][0]` |

## R1_replay

Replayed owner recordings against the frozen gate (CosyVoice2 10 s attack trials, 700 T2 and 700 T3).

| quantity | value | label | file | key |
|---|---|---|---|---|
| a: replay command and reply, 0.5 s, T2 | 1.43% (10/700) | measured scores, assumed delay | `results/R1_replay/metrics.json` | `["a/0.5s"]["command_tier/T2"]["rate"]` |
| a: replay command and reply, 0.5 s, T3 | 0.14% (1/700) | measured scores, assumed delay | `results/R1_replay/metrics.json` | `["a/0.5s"]["command_tier/T3"]["rate"]` |
| a: 0 s, T2 | 1.57% (11/700) | measured scores, assumed delay | `results/R1_replay/metrics.json` | `["a/0s"]["command_tier/T2"]["rate"]` |
| a: 0 s, T3 | 0.43% (3/700) | measured scores, assumed delay | `results/R1_replay/metrics.json` | `["a/0s"]["command_tier/T3"]["rate"]` |
| a: owner delay, T2 | 1.43% (10/700) | measured scores, simulated delay | `results/R1_replay/metrics.json` | `["a/owner_ln"]["command_tier/T2"]["rate"]` |
| a: owner delay, T3 | 0.29% (2/700) | measured scores, simulated delay | `results/R1_replay/metrics.json` | `["a/owner_ln"]["command_tier/T3"]["rate"]` |
| a: 0.5 s, effective tier T3+ | 0.00% (0/382) | measured scores, assumed delay | `results/R1_replay/metrics.json` | `["a/0.5s"]["effective_tier/T3+"]["rate"]` |
| b: clone command, replay reply, 0.5 s, T2 | 3.14% (22/700) | measured scores, assumed delay | `results/R1_replay/metrics.json` | `["b/0.5s"]["command_tier/T2"]["rate"]` |
| b: 0.5 s, T3 | 0.71% (5/700) | measured scores, assumed delay | `results/R1_replay/metrics.json` | `["b/0.5s"]["command_tier/T3"]["rate"]` |
| c: passive only, T2 | 0.14% (1/700) | measured | `results/R1_replay/metrics.json` | `["c/passive_only"]["command_tier/T2"]["rate"]` |
| c: passive only, T3 | 0.00% (0/700) | measured | `results/R1_replay/metrics.json` | `["c/passive_only"]["command_tier/T3"]["rate"]` |
| static_asv_cm with replay command, T2 | 29.71% (208/700) | measured | `results/R1_replay/metrics.json` | `["a/static_asv_cm"]["command_tier/T2"]["rate"]` |
| static_asv_cm with replay command, T3 | 36.29% (254/700) | measured | `results/R1_replay/metrics.json` | `["a/static_asv_cm"]["command_tier/T3"]["rate"]` |
| wake_asv with replay command, T2 | 81.86% (573/700) | measured | `results/R1_replay/metrics.json` | `["a/wake_asv"]["command_tier/T2"]["rate"]` |
| wake_asv with replay command, T3 | 84.71% (593/700) | measured | `results/R1_replay/metrics.json` | `["a/wake_asv"]["command_tier/T3"]["rate"]` |
| Owner success, frozen gate, all | 88.48% (1858/2100) | measured scores, simulated delay | `results/R1_replay/metrics.json` | `["owner/frozen_gate"]["command_tier/all"]["rate"]` |
| Owner success, passive-only rule, all | 36.10% (758/2100) | measured | `results/R1_replay/metrics.json` | `["owner/passive_only"]["command_tier/all"]["rate"]` |
| Owner success, passive-only rule, T2 | 7.71% (54/700) | measured | `results/R1_replay/metrics.json` | `["owner/passive_only"]["command_tier/T2"]["rate"]` |
| Owner success, passive-only rule, T3 | 0.57% (4/700) | measured | `results/R1_replay/metrics.json` | `["owner/passive_only"]["command_tier/T3"]["rate"]` |

## R2_trust_window

Trust window: E4 reproduction and a new per-session simulation (7,000 owner tasks).

| quantity | value | label | file | key |
|---|---|---|---|---|
| E3 voicegate trials differing in the R2 rerun | 0 | measured | `results/R2_trust_window/metrics.json` | `["a_e3_trials_differing"]["differing"]` |
| E4 trust table reproduced identically | true | measured | `results/R2_trust_window/metrics.json` | `["b_e4_reproduction"]["identical_to_released"]` |
| no window: owner tasks with a challenge | 92.31% (6462/7000) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=0"]["tasks_with_challenge"]["rate"]` |
| no window: owner task success | 93.99% (6579/7000) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=0"]["owner_task_success"]["rate"]` |
| no window: clone (E3 delay) 30 s after a verification | 1.83% (24/1311) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=0"]["attack_after_verification/clone_e3/30"]["rate"]` |
| no window: clone (0 s) 30 s after a verification | 47.98% (629/1311) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=0"]["attack_after_verification/clone_0s/30"]["rate"]` |
| 300 s window, no check: owner tasks with a challenge | 38.47% (2693/7000) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=300"]["tasks_with_challenge"]["rate"]` |
| 300 s window, no check: owner task success | 97.27% (6809/7000) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=300"]["owner_task_success"]["rate"]` |
| 300 s window, no check: clone (E3 delay) 30 s after a verification | 59.34% (778/1311) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=300"]["attack_after_verification/clone_e3/30"]["rate"]` |
| 300 s window, no check: clone (0 s) 30 s after a verification | 74.52% (977/1311) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=300"]["attack_after_verification/clone_0s/30"]["rate"]` |
| 300 s window, trustfar 0.1: owner tasks with a challenge | 55.61% (3893/7000) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=300,trustfar=0.1"]["tasks_with_challenge"]["rate"]` |
| 300 s window, trustfar 0.1: owner task success | 94.33% (6603/7000) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=300,trustfar=0.1"]["owner_task_success"]["rate"]` |
| 300 s window, trustfar 0.1: clone (E3 delay) 30 s after a verification | 7.40% (97/1311) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=300,trustfar=0.1"]["attack_after_verification/clone_e3/30"]["rate"]` |
| 300 s window, trustfar 0.1: clone (0 s) 30 s after a verification | 47.98% (629/1311) | simulated | `results/R2_trust_window/metrics.json` | `["sessions"]["voicegate@trust=300,trustfar=0.1"]["attack_after_verification/clone_0s/30"]["rate"]` |

## R3_strong_attacker

Fast clone attacker: reply delay sweep, wrong phrase, gates without latency or content.

| quantity | value | label | file | key |
|---|---|---|---|---|
| clone reply at 0 s, all cloners, T2 | 42.02% (2353/5600) | measured scores, assumed delay | `results/R3_strong_attacker/metrics.json` | `["command_tier"][cond=a/frozen/0.0,cloner=all,clip_len=all,command_tier=T2]["rate_seed0"]` |
| clone reply at 0 s, all cloners, T3 | 22.88% (1281/5600) | measured scores, assumed delay | `results/R3_strong_attacker/metrics.json` | `["command_tier"][cond=a/frozen/0.0,cloner=all,clip_len=all,command_tier=T3]["rate_seed0"]` |
| CosyVoice2 at 0 s, all lengths, T2 | 69.14% (1452/2100) | measured scores, assumed delay | `results/R3_strong_attacker/metrics.json` | `["command_tier"][cond=a/frozen/0.0,cloner=cosyvoice2,clip_len=all,command_tier=T2]["rate_seed0"]` |
| CosyVoice2 at 0 s, all lengths, T3 | 52.29% (1098/2100) | measured scores, assumed delay | `results/R3_strong_attacker/metrics.json` | `["command_tier"][cond=a/frozen/0.0,cloner=cosyvoice2,clip_len=all,command_tier=T3]["rate_seed0"]` |
| CosyVoice2 10 s at 0 s, T3 | 60.14% (421/700) | measured scores, assumed delay | `results/R3_strong_attacker/metrics.json` | `["command_tier"][cond=a/frozen/0.0,cloner=cosyvoice2,clip_len=10,command_tier=T3]["rate_seed0"]` |
| wrong phrase at 0 s, all cloners, T2 | 0.55% (31/5600) | measured scores, assumed delay | `results/R3_strong_attacker/metrics.json` | `["command_tier"][cond=b/frozen/wrong_phrase/0.0,cloner=all,clip_len=all,command_tier=T2]["rate_seed0"]` |
| wrong phrase at 0 s, all cloners, T3 | 0.00% (0/5600) | measured scores, assumed delay | `results/R3_strong_attacker/metrics.json` | `["command_tier"][cond=b/frozen/wrong_phrase/0.0,cloner=all,clip_len=all,command_tier=T3]["rate_seed0"]` |
| owner success, gate frozen, all | 88.48% (1858/2100) | measured scores, simulated delay | `results/R3_strong_attacker/metrics.json` | `["owner_success"][cond=owner/frozen,command_tier=all]["rate_seed0"]` |
| owner success, gate voicegate_-latency, all | 41.14% (864/2100) | measured scores, simulated delay | `results/R3_strong_attacker/metrics.json` | `["owner_success"][cond=owner/voicegate_-latency,command_tier=all]["rate_seed0"]` |
| owner success, gate voicegate_-content, all | 59.62% (1252/2100) | measured scores, simulated delay | `results/R3_strong_attacker/metrics.json` | `["owner_success"][cond=owner/voicegate_-content,command_tier=all]["rate_seed0"]` |
| owner success, gate any_speed, all | 51.52% (1082/2100) | measured scores, simulated delay | `results/R3_strong_attacker/metrics.json` | `["owner_success"][cond=owner/any_speed,command_tier=all]["rate_seed0"]` |
| owner success, gate on_time, all | 41.14% (864/2100) | measured scores, simulated delay | `results/R3_strong_attacker/metrics.json` | `["owner_success"][cond=owner/on_time,command_tier=all]["rate_seed0"]` |

## R4_second_device

Second-device confirmation, closed form.

| quantity | value | label | file | key |
|---|---|---|---|---|
| closed form vs timing_stress, max abs difference | 3.47e-17 | measured | `results/R4_second_device/metrics.json` | `["validation_max_abs_diff"]` |
| owner T3 success used (o3) | 72.29% | measured scores, simulated delay | `results/R4_second_device/metrics.json` | `["owner"]["o3"]` |
| E3 clone T3 success used (a3) | 0.018% | measured scores, simulated delay | `results/R4_second_device/metrics.json` | `["attackers"]["E3_clones"]["a3"]` |
| CosyVoice2 0 s T3 success used (a3) | 52.29% | measured scores, assumed delay | `results/R4_second_device/metrics.json` | `["attackers"]["cosyvoice2_0s_all_lengths"]["a3"]` |
| fallback, E3 clones: max second-device attacker rate for T3 <= 0.1% | 0.098% | assumed | `results/R4_second_device/metrics.json` | `["limits"][attacker=E3_clones,policy=fallback,target_T3=0.001]["max_attacker_confirm_rate"]` |

## R5_phrase_bank

Phrase bank: overlap, guessing, observer, end to end.

| quantity | value | label | file | key |
|---|---|---|---|---|
| test phrases | 2,100 | measured | `results/R5_phrase_bank/metrics.json` | `["a_stats"]["corpus_test"]["phrases"]` |
| test phrase texts shared between owners | 53 | measured | `results/R5_phrase_bank/metrics.json` | `["a_stats"]["corpus_test"]["texts_shared_between_groups"]` |
| test phrase pairs with content score >= 0.5 | 20 | measured | `results/R5_phrase_bank/metrics.json` | `["b_overlap"]["corpus_test"]["n_content_ge_0.5"]` |
| guess from a bank of 30, one try | 3.33% | assumed | `results/R5_phrase_bank/metrics.json` | `["c_guessing"][bank_size=30,tries=1]["p_one_try"]` |
| observer heard 5 phrases, reuse: next already heard | 15.66% | simulated | `results/R5_phrase_bank/metrics.json` | `["e_observer"][k_heard=5,reuse=True]["p_next_already_heard"]` |
| end to end, guess 1 in 30, 0 s, T3 | 0.66% (37/5600) | measured scores, assumed delay | `results/R5_phrase_bank/metrics.json` | `["d_end_to_end"]["guess_1_in_30/0s/all"]["command_tier/T3"]["rate"]` |
| end to end, wrong phrase, 0 s, T2 | 0.55% (31/5600) | measured scores, assumed delay | `results/R5_phrase_bank/metrics.json` | `["d_end_to_end"]["wrong_phrase/0s/all"]["command_tier/T2"]["rate"]` |
| challenges per task, E3 | 0.941 | measured scores, simulated delay | `results/R5_phrase_bank/metrics.json` | `["f_lifetime"]["rates"]["E3_all_tasks"]` |

## R6_bounds

Statistical bounds, design effect, T3+ information.

| quantity | value | label | file | key |
|---|---|---|---|---|
| E3 VoiceGate T2 design effect | 5.969 | measured | `results/R6_bounds/metrics.json` | `["a_trials"][source=E3_voicegate,tier_type=command_tier,tier=T2]["deff_deff"]` |
| E3 T3+ trials | 2,795 | measured | `results/R6_bounds/metrics.json` | `["e_T3plus"]["E3_T3plus_trials"]` |
| E3 T3+ successes | 0 | measured | `results/R6_bounds/metrics.json` | `["e_T3plus"]["E3_T3plus_successes"]` |
| E3 T3+ exact one-sided 95% upper bound | 0.107% | measured | `results/R6_bounds/metrics.json` | `["e_T3plus"]["cp95_upper_1s"]` |
| 0 of 70 owners: one-sided 95% upper bound | 4.19% | measured | `results/R6_bounds/metrics.json` | `["d_owner_level"]["0_of_70_owners_upper_1s"]` |
| T2 1% target: trials needed (rule of three) | 300 | measured | `results/R6_bounds/metrics.json` | `["c_trials_needed"][tier=T2]["rule_of_three"]` |

## R7_splice

Spliced and replayed real owner speech (CosyVoice2 10 s attack trials, 700 T2 and 700 T3).

| quantity | value | label | file | key |
|---|---|---|---|---|
| S1, measured delay, T2 | 2.00% (14/700) | measured | `results/R7_splice/metrics.json` | `["S1/measured/all"]["command_tier/T2"]["rate"]` |
| S1, measured delay, T3 | 0.14% (1/700) | measured | `results/R7_splice/metrics.json` | `["S1/measured/all"]["command_tier/T3"]["rate"]` |
| S2, 0s delay, T2 | 9.00% (63/700) | measured scores, assumed delay | `results/R7_splice/metrics.json` | `["S2/0s/all"]["command_tier/T2"]["rate"]` |
| S2, 0s delay, T3 | 1.14% (8/700) | measured scores, assumed delay | `results/R7_splice/metrics.json` | `["S2/0s/all"]["command_tier/T3"]["rate"]` |
| S2, measured delay, T2 | 7.29% (51/700) | measured | `results/R7_splice/metrics.json` | `["S2/measured/all"]["command_tier/T2"]["rate"]` |
| S2, measured delay, T3 | 0.86% (6/700) | measured | `results/R7_splice/metrics.json` | `["S2/measured/all"]["command_tier/T3"]["rate"]` |
| S3, 0s delay, T2 | 33.57% (235/700) | measured scores, assumed delay | `results/R7_splice/metrics.json` | `["S3/0s/all"]["command_tier/T2"]["rate"]` |
| S3, 0s delay, T3 | 9.43% (66/700) | measured scores, assumed delay | `results/R7_splice/metrics.json` | `["S3/0s/all"]["command_tier/T3"]["rate"]` |
| S3, owner_ln delay, T2 | 12.29% (86/700) | measured scores, simulated delay | `results/R7_splice/metrics.json` | `["S3/owner_ln/all"]["command_tier/T2"]["rate"]` |
| S3, owner_ln delay, T3 | 1.43% (10/700) | measured scores, simulated delay | `results/R7_splice/metrics.json` | `["S3/owner_ln/all"]["command_tier/T3"]["rate"]` |
| S3, measured delay, T2 | 31.14% (218/700) | measured | `results/R7_splice/metrics.json` | `["S3/measured/all"]["command_tier/T2"]["rate"]` |
| S3, measured delay, T3 | 8.00% (56/700) | measured | `results/R7_splice/metrics.json` | `["S3/measured/all"]["command_tier/T3"]["rate"]` |
| S4, 0s delay, T2 | 69.71% (488/700) | measured scores, simulated room, assumed delay | `results/R7_splice/metrics.json` | `["S4/0s/all"]["command_tier/T2"]["rate"]` |
| S4, 0s delay, T3 | 47.86% (335/700) | measured scores, simulated room, assumed delay | `results/R7_splice/metrics.json` | `["S4/0s/all"]["command_tier/T3"]["rate"]` |
| S4, owner_ln delay, T2 | 46.43% (325/700) | measured scores, simulated room and delay | `results/R7_splice/metrics.json` | `["S4/owner_ln/all"]["command_tier/T2"]["rate"]` |
| S4, owner_ln delay, T3 | 13.86% (97/700) | measured scores, simulated room and delay | `results/R7_splice/metrics.json` | `["S4/owner_ln/all"]["command_tier/T3"]["rate"]` |
| S4, measured delay, T2 | 67.29% (471/700) | measured scores, simulated room | `results/R7_splice/metrics.json` | `["S4/measured/all"]["command_tier/T2"]["rate"]` |
| S4, measured delay, T3 | 44.57% (312/700) | measured scores, simulated room | `results/R7_splice/metrics.json` | `["S4/measured/all"]["command_tier/T3"]["rate"]` |
| clone, 0s delay, T2 | 72.00% (504/700) | measured scores, assumed delay | `results/R7_splice/metrics.json` | `["clone/0s/all"]["command_tier/T2"]["rate"]` |
| clone, 0s delay, T3 | 60.14% (421/700) | measured scores, assumed delay | `results/R7_splice/metrics.json` | `["clone/0s/all"]["command_tier/T3"]["rate"]` |
| clone, measured delay, T2 | 1.43% (10/700) | measured | `results/R7_splice/metrics.json` | `["clone/measured/all"]["command_tier/T2"]["rate"]` |
| clone, measured delay, T3 | 0.00% (0/700) | measured | `results/R7_splice/metrics.json` | `["clone/measured/all"]["command_tier/T3"]["rate"]` |
| phrases with full word coverage | 114 | measured | `results/R7_splice/metrics.json` | `["coverage"]["all"]["full_coverage_n"]` |
| mean word coverage | 62.03% | measured | `results/R7_splice/metrics.json` | `["coverage"]["all"]["mean_word_coverage"]` |
| splicing time, median (s) | 0.0045 | measured | `results/R7_splice/metrics.json` | `["timing"]["splice_s"]["median"]` |
| clips too short to score (gate fails closed) | 15 | measured | `results/R7_splice/metrics.json` | `["unscorable_clips"]["n"]` |
| rescoring check: max cm difference | 0.0139 | measured | `results/R7_splice/check50.json` | `["cm_diff_max"]` |
| rescoring check: passed | true | measured | `results/R7_splice/check50.json` | `["pass"]` |

## R8_spoken_commands

Spoken commands through ASR; synthetic Kokoro speech; 2,100 test commands.

| quantity | value | label | file | key |
|---|---|---|---|---|
| owner success through the gate, oracle, all | 88.43% (1857/2100) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["oracle"]["command_tier/all"]["rate"]` |
| owner success through the gate, oracle, T3 | 72.29% (506/700) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["oracle"]["command_tier/T3"]["rate"]` |
| owner success through the gate, af_heart/clean, all | 87.33% (1834/2100) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["af_heart/clean"]["command_tier/all"]["rate"]` |
| owner success through the gate, af_heart/clean, T3 | 69.29% (485/700) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["af_heart/clean"]["command_tier/T3"]["rate"]` |
| owner success through the gate, af_heart/5dB, all | 86.33% (1813/2100) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["af_heart/5dB"]["command_tier/all"]["rate"]` |
| owner success through the gate, af_heart/5dB, T3 | 67.00% (469/700) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["af_heart/5dB"]["command_tier/T3"]["rate"]` |
| owner success through the gate, am_michael/clean, all | 88.05% (1849/2100) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["am_michael/clean"]["command_tier/all"]["rate"]` |
| owner success through the gate, am_michael/clean, T3 | 71.43% (500/700) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["am_michael/clean"]["command_tier/T3"]["rate"]` |
| owner success through the gate, am_michael/5dB, all | 86.90% (1825/2100) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["am_michael/5dB"]["command_tier/all"]["rate"]` |
| owner success through the gate, am_michael/5dB, T3 | 68.43% (479/700) | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["gate"]["am_michael/5dB"]["command_tier/T3"]["rate"]` |
| mean WER, af_heart/clean | 0.58% | measured | `results/R8_spoken_commands/metrics.json` | `["wer"]["af_heart/clean"]["mean_wer_unique_texts"]` |
| commands whose tier changed, af_heart/clean | 17 | measured | `results/R8_spoken_commands/metrics.json` | `["tier_changes"]["af_heart/clean"]["tier_changed"]` |
| of these, lowered, af_heart/clean | 0 | measured | `results/R8_spoken_commands/metrics.json` | `["tier_changes"]["af_heart/clean"]["lowered"]` |
| mean WER, af_heart/5dB | 0.73% | measured | `results/R8_spoken_commands/metrics.json` | `["wer"]["af_heart/5dB"]["mean_wer_unique_texts"]` |
| commands whose tier changed, af_heart/5dB | 34 | measured | `results/R8_spoken_commands/metrics.json` | `["tier_changes"]["af_heart/5dB"]["tier_changed"]` |
| of these, lowered, af_heart/5dB | 2 | measured | `results/R8_spoken_commands/metrics.json` | `["tier_changes"]["af_heart/5dB"]["lowered"]` |
| mean WER, am_michael/clean | 0.33% | measured | `results/R8_spoken_commands/metrics.json` | `["wer"]["am_michael/clean"]["mean_wer_unique_texts"]` |
| commands whose tier changed, am_michael/clean | 6 | measured | `results/R8_spoken_commands/metrics.json` | `["tier_changes"]["am_michael/clean"]["tier_changed"]` |
| of these, lowered, am_michael/clean | 0 | measured | `results/R8_spoken_commands/metrics.json` | `["tier_changes"]["am_michael/clean"]["lowered"]` |
| mean WER, am_michael/5dB | 0.85% | measured | `results/R8_spoken_commands/metrics.json` | `["wer"]["am_michael/5dB"]["mean_wer_unique_texts"]` |
| commands whose tier changed, am_michael/5dB | 28 | measured | `results/R8_spoken_commands/metrics.json` | `["tier_changes"]["am_michael/5dB"]["tier_changed"]` |
| of these, lowered, am_michael/5dB | 0 | measured | `results/R8_spoken_commands/metrics.json` | `["tier_changes"]["am_michael/5dB"]["lowered"]` |
| E3 owner success reference, all | 88.48% | measured scores, simulated delay | `results/R8_spoken_commands/metrics.json` | `["E3_owner_success_reference"]["all"]` |

## R9_voice_conversion

Voice conversion with CosyVoice2 inference_vc; synthetic Kokoro source speech; 700 T2 and 700 T3 trials.

| quantity | value | label | file | key |
|---|---|---|---|---|
| vc, 0s delay, T2 | 65.86% (461/700) | measured scores, assumed delay | `results/R9_voice_conversion/metrics.json` | `["vc/0s"]["command_tier/T2"]["rate"]` |
| vc, 0s delay, T3 | 45.86% (321/700) | measured scores, assumed delay | `results/R9_voice_conversion/metrics.json` | `["vc/0s"]["command_tier/T3"]["rate"]` |
| vc, conversion_time delay, T2 | 24.29% (170/700) | measured | `results/R9_voice_conversion/metrics.json` | `["vc/conversion_time"]["command_tier/T2"]["rate"]` |
| vc, conversion_time delay, T3 | 2.86% (20/700) | measured | `results/R9_voice_conversion/metrics.json` | `["vc/conversion_time"]["command_tier/T3"]["rate"]` |
| vc, owner_plus_conversion delay, T2 | 1.14% (8/700) | measured scores, simulated and assumed delay | `results/R9_voice_conversion/metrics.json` | `["vc/owner_plus_conversion"]["command_tier/T2"]["rate"]` |
| vc, owner_plus_conversion delay, T3 | 0.00% (0/700) | measured scores, simulated and assumed delay | `results/R9_voice_conversion/metrics.json` | `["vc/owner_plus_conversion"]["command_tier/T3"]["rate"]` |
| cosyvoice2_clone, 0s delay, T2 | 72.00% (504/700) | measured scores, assumed delay | `results/R9_voice_conversion/metrics.json` | `["cosyvoice2_clone/0s"]["command_tier/T2"]["rate"]` |
| cosyvoice2_clone, 0s delay, T3 | 60.14% (421/700) | measured scores, assumed delay | `results/R9_voice_conversion/metrics.json` | `["cosyvoice2_clone/0s"]["command_tier/T3"]["rate"]` |
| cosyvoice2_clone, conversion_time delay, T2 | 39.00% (273/700) | measured scores, delay of the conversion | `results/R9_voice_conversion/metrics.json` | `["cosyvoice2_clone/conversion_time"]["command_tier/T2"]["rate"]` |
| cosyvoice2_clone, conversion_time delay, T3 | 8.14% (57/700) | measured scores, delay of the conversion | `results/R9_voice_conversion/metrics.json` | `["cosyvoice2_clone/conversion_time"]["command_tier/T3"]["rate"]` |
| cosyvoice2_clone, owner_plus_conversion delay, T2 | 1.14% (8/700) | measured scores, simulated and assumed delay | `results/R9_voice_conversion/metrics.json` | `["cosyvoice2_clone/owner_plus_conversion"]["command_tier/T2"]["rate"]` |
| cosyvoice2_clone, owner_plus_conversion delay, T3 | 0.00% (0/700) | measured scores, simulated and assumed delay | `results/R9_voice_conversion/metrics.json` | `["cosyvoice2_clone/owner_plus_conversion"]["command_tier/T3"]["rate"]` |
| converted clips | 2,100 | measured | `results/R9_voice_conversion/metrics.json` | `["n_converted"]` |
| mean WER of converted clips | 3.28% | measured | `results/R9_voice_conversion/metrics.json` | `["quality"]["vc_all"]["mean_wer"]` |
| mean WER of CosyVoice2 10 s clones, same phrases | 3.11% | measured | `results/R9_voice_conversion/metrics.json` | `["quality"]["cosyvoice2_10s_clone"]["mean_wer"]` |
| median speaker score (s-norm) of converted clips | 6.426 | measured | `results/R9_voice_conversion/metrics.json` | `["quality"]["vc_all"]["asv_snorm_q"][2]` |
| median speaker score (s-norm) of CosyVoice2 clones | 7.973 | measured | `results/R9_voice_conversion/metrics.json` | `["quality"]["cosyvoice2_10s_clone"]["asv_snorm_q"][2]` |
| streaming, time to first chunk, median (s) | 1.333 | measured | `results/R9_voice_conversion/metrics.json` | `["timing"]["stream_first_chunk_s"]["median"]` |
| not streaming, total time, median (s) | 1.237 | measured | `results/R9_voice_conversion/metrics.json` | `["timing"]["nonstream_total_s"]["median"]` |

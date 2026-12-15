#!/bin/bash 

save_dir=ascad_n0
log=./result/$save_dir/optuna_log.txt \

## to run a whole parameter search:
# python ./src/train_search.py --data ascad \
#     --data_file  ../data/ASCAD_f/ASCAD.h5 \
#     --target_byte 2 \
#     --output_dir ./result/$save_dir \
#     --logging_file ./result/$save_dir/search_log.txt \
#     --study_name ascad_n0


python ./src/param_importance.py --study_name ascad_n0 \
    --search_log_file $log \
    --quantile 0.2 \
    --fix 5.5450 \
    --fig_save_path ./result/$save_dir

# to run a training process with searched configuration:
# config_file=./result/${save_dir}/config.json
# python ./src/train.py --data ascad \
#     --data_file  ../data/ASCAD_f/ASCAD.h5 \
#     --target_byte 2 \
#     --config_file $config_file \
#     --metric loss \
#     --output_dir ./result/$save_dir \
#     --save_prefix ${save_dir} \
#     --logging_file ./result/$save_dir/train_log.txt \
#     --num_trace_attack 1000 \
#     --num_attack 100 \

# ## to test a trained model:
# python ./src/test.py --data ascad \
#     --data_file  ../data/ASCAD_f/ASCAD.h5 \
#     --model_file ./result/$save_dir/trained_models/${save_dir}_best.pt \
#     --config_file $config_file \
#     --target_byte 2 \
#     --num_trace_attack 5000 \
#     --num_attack 100 \
#     --output_dir ./result/$save_dir \
#     --save_prefix ${save_dir} \
#     --logging_file ./result/$save_dir/test_log.txt \
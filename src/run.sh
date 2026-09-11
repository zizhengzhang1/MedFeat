# to run:
# bash src/run.sh  (from the project root)

python ./src/run.py \
  --data example \
  --task_name deterioration \
  --model_name xgb \
  --num_iterations 3 \
  --num_islands 2 \
  --size_of_island 3 \
  --random_state 42 \
  --llm gpt-4o-2024-11-20
import json
import os
import re
import shutil
import time

import numpy as np
import tqdm
from absl import app, flags
from ml_collections import config_flags
from tensorboardX import SummaryWriter

from binary_learner import BinaryLearner
from custom_dataset import CustomTrajectoryDataset
from custom_env import DEFAULT_ENV_NAME, MachineMaintenanceEnv, random_viable_action, threshold_policy
from evaluation import evaluate, evaluate_policy_fn, load_reference_policy

FLAGS = flags.FLAGS

flags.DEFINE_string('dataset_path', None, 'Path to the saved trajectory pickle.')
flags.DEFINE_string('save_dir', './tmp_custom/', 'Tensorboard logging dir.')
flags.DEFINE_integer('seed', 42, 'Random seed.')
flags.DEFINE_string('env_name', DEFAULT_ENV_NAME, 'Environment name.')
flags.DEFINE_integer('num_machines', 25, 'Number of machines.')
flags.DEFINE_integer('horizon', 100, 'Episode horizon for evaluation.')
flags.DEFINE_integer('eval_episodes', 10,
                     'Number of episodes used for evaluation.')
flags.DEFINE_integer('fixed_eval_seed', None,
                     'If set, reuse the same evaluation episodes at every checkpoint.')
flags.DEFINE_integer('log_interval', 1000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 5000, 'Eval interval.')
flags.DEFINE_integer('checkpoint_interval', 5000, 'Checkpoint save interval.')
flags.DEFINE_list('eval_steps', None,
                  'Optional explicit evaluation steps, e.g. 1,100,200,900.')
flags.DEFINE_integer('batch_size', 256, 'Mini batch size.')
flags.DEFINE_integer('max_steps', int(1e6), 'Number of training steps.')
flags.DEFINE_boolean('tqdm', True, 'Use tqdm progress bar.')
flags.DEFINE_boolean('reward_is_negative_cost', True,
                     'Use reward = -cost when loading data and evaluating.')
flags.DEFINE_float('actor_lr', 3e-4, 'Actor learning rate.')
flags.DEFINE_float('value_lr', 3e-4, 'Value learning rate.')
flags.DEFINE_float('critic_lr', 3e-4, 'Critic learning rate.')
flags.DEFINE_float('discount', 0.99, 'Discount factor.')
flags.DEFINE_float('tau', 0.005, 'Target network update rate.')
flags.DEFINE_float('expectile', 0.8, 'Expectile for value regression.')
flags.DEFINE_float('temperature', 0.1, 'Advantage weighting temperature.')
flags.DEFINE_multi_integer('hidden_dims', [256, 256],
                           'Hidden layer widths for MLPs.')
flags.DEFINE_enum('opt_decay_schedule', 'cosine', ['cosine', 'none'],
                  'Actor optimizer schedule.')
flags.DEFINE_boolean('disable_tensorboard', False,
                     'Disable tensorboard logging.')
flags.DEFINE_boolean('run_baseline_eval', True,
                     'Evaluate random and threshold baselines before training.')
flags.DEFINE_string('policy_path', None,
                    'Optional path to an optimal/reference policy pickle for evaluation metrics.')
flags.DEFINE_list('extra_policy_paths', [],
                  'Optional comma-separated reference policy pickles for additional match metrics.')
flags.DEFINE_string('resume_checkpoint_dir', None,
                    'Optional checkpoint directory to resume training from.')
flags.DEFINE_integer('resume_step', None,
                     'Optional training step to resume from. If omitted, infer from checkpoint directory name.')
config_flags.DEFINE_config_file(
    'config',
    None,
    'File path to the machine benchmark hyperparameter configuration.',
    lock_config=False)


class _NoOpSummaryWriter(object):
    def add_scalar(self, *args, **kwargs):
        pass

    def add_histogram(self, *args, **kwargs):
        pass

    def flush(self):
        pass


def _checkpoint_dir(save_dir: str, step: int) -> str:
    return os.path.join(save_dir, 'checkpoints', f'step_{step:07d}')


def _best_checkpoint_dir(save_dir: str) -> str:
    return os.path.join(save_dir, 'checkpoints', 'best')


def _infer_resume_step(checkpoint_dir: str) -> int:
    match = re.search(r'step_(\d+)', checkpoint_dir)
    if match is None:
        raise ValueError(
            'Could not infer resume step from checkpoint directory name. '
            'Pass --resume_step explicitly.')
    return int(match.group(1))


def _build_eval_row(step: int, eval_stats, checkpoint_dir=None):
    row = {
        'step': int(step),
        'return': float(eval_stats['discounted_return']),
        'return_std': float(eval_stats.get('discounted_return_std', np.nan)),
        'undiscounted_return': float(eval_stats['return']),
        'undiscounted_return_std': float(eval_stats.get('return_std', np.nan)),
        'length': float(eval_stats['length']),
        'length_std': float(eval_stats.get('length_std', np.nan)),
        'cost': float(eval_stats.get('discounted_cost', np.nan)),
        'cost_std': float(eval_stats.get('discounted_cost_std', np.nan)),
        'undiscounted_cost': float(eval_stats.get('cost', np.nan)),
        'undiscounted_cost_std': float(eval_stats.get('cost_std', np.nan)),
        'action_ones_per_step': float(
            eval_stats.get('action_ones_per_step', np.nan)),
        'action_ones_per_step_std': float(
            eval_stats.get('action_ones_per_step_std', np.nan)),
        'action_activation_rate': float(
            eval_stats.get('action_activation_rate', np.nan)),
        'action_activation_rate_std': float(
            eval_stats.get('action_activation_rate_std', np.nan)),
        'corrections': float(eval_stats.get('corrections', np.nan)),
        'corrections_std': float(eval_stats.get('corrections_std', np.nan)),
        'raw_invalid_action_count': float(
            eval_stats.get('raw_invalid_action_count',
                           eval_stats.get('corrections', np.nan))),
        'raw_invalid_action_count_std': float(
            eval_stats.get('raw_invalid_action_count_std',
                           eval_stats.get('corrections_std', np.nan))),
        'raw_invalid_action_rate': float(
            eval_stats.get('raw_invalid_action_rate', np.nan)),
        'raw_invalid_action_rate_std': float(
            eval_stats.get('raw_invalid_action_rate_std', np.nan)),
        'full_match_pct': float(eval_stats.get('full_match_pct', np.nan)),
        'full_match_pct_std': float(
            eval_stats.get('full_match_pct_std', np.nan)),
        'projected_full_match_pct': float(
            eval_stats.get('projected_full_match_pct',
                           eval_stats.get('full_match_pct', np.nan))),
        'projected_full_match_pct_std': float(
            eval_stats.get('projected_full_match_pct_std',
                           eval_stats.get('full_match_pct_std', np.nan))),
        'raw_full_match_pct': float(
            eval_stats.get('raw_full_match_pct', np.nan)),
        'raw_full_match_pct_std': float(
            eval_stats.get('raw_full_match_pct_std', np.nan)),
        'match_distribution': eval_stats.get('match_distribution'),
        'projected_match_distribution': eval_stats.get(
            'projected_match_distribution',
            eval_stats.get('match_distribution')),
        'raw_match_distribution': eval_stats.get('raw_match_distribution'),
        'checkpoint_dir': checkpoint_dir,
        'is_best_so_far': False,
    }
    for key, value in eval_stats.items():
        if key.startswith((
            'full_match_pct_',
            'projected_full_match_pct_',
            'raw_full_match_pct_',
            'match_distribution_',
            'projected_match_distribution_',
            'raw_match_distribution_',
        )):
            row[key] = value
    return row


def _load_extra_reference_policies(policy_paths):
    extra_reference_policies = {}
    for policy_path in policy_paths or []:
        if not policy_path:
            continue
        policy = load_reference_policy(policy_path)
        if isinstance(policy, dict) and policy.get('policy_type') == 'component_threshold':
            label = f"t{int(policy.get('threshold', 2))}"
        else:
            label = os.path.splitext(os.path.basename(policy_path))[0]
        extra_reference_policies[label] = policy
    return extra_reference_policies


def main(_):
    if FLAGS.dataset_path is None:
        raise ValueError('--dataset_path must be provided.')

    if FLAGS.fixed_eval_seed is not None:
        np.random.seed(FLAGS.seed)

    os.makedirs(FLAGS.save_dir, exist_ok=True)

    config = {}
    if FLAGS.config is not None:
        config.update(dict(FLAGS.config))

    def resolve_config(name, default_flag_value):
        if FLAGS[name].present:
            return default_flag_value
        return config.get(name, default_flag_value)

    actor_lr = resolve_config('actor_lr', FLAGS.actor_lr)
    value_lr = resolve_config('value_lr', FLAGS.value_lr)
    critic_lr = resolve_config('critic_lr', FLAGS.critic_lr)
    discount = resolve_config('discount', FLAGS.discount)
    tau = resolve_config('tau', FLAGS.tau)
    expectile = resolve_config('expectile', FLAGS.expectile)
    temperature = resolve_config('temperature', FLAGS.temperature)
    if FLAGS['hidden_dims'].present:
        hidden_dims = tuple(FLAGS.hidden_dims)
    else:
        hidden_dims = tuple(config.get('hidden_dims', tuple(FLAGS.hidden_dims)))
    opt_schedule = resolve_config('opt_decay_schedule', FLAGS.opt_decay_schedule)
    custom_eval_steps = None
    if FLAGS.eval_steps:
        custom_eval_steps = {int(step) for step in FLAGS.eval_steps}

    run_start_time = time.perf_counter()
    train_wall_time_sec = 0.0
    eval_wall_time_sec = 0.0
    if FLAGS.disable_tensorboard:
        summary_writer = _NoOpSummaryWriter()
    else:
        try:
            summary_writer = SummaryWriter(os.path.join(FLAGS.save_dir, 'tb',
                                                        str(FLAGS.seed)),
                                           write_to_disk=True)
        except Exception:
            summary_writer = _NoOpSummaryWriter()

    env = MachineMaintenanceEnv(num_machines=FLAGS.num_machines,
                                horizon=FLAGS.horizon,
                                reward_is_negative_cost=FLAGS.reward_is_negative_cost,
                                seed=FLAGS.seed,
                                env_name=FLAGS.env_name)
    env.seed(FLAGS.seed)
    env.action_space.seed(FLAGS.seed)
    env.observation_space.seed(FLAGS.seed)

    dataset = CustomTrajectoryDataset(
        trajectory_path=FLAGS.dataset_path,
        reward_is_negative_cost=FLAGS.reward_is_negative_cost)
    reference_policy = None
    if FLAGS.policy_path:
        reference_policy = load_reference_policy(FLAGS.policy_path)
    extra_reference_policies = _load_extra_reference_policies(FLAGS.extra_policy_paths)

    baseline_stats = {}
    if FLAGS.run_baseline_eval and FLAGS.resume_checkpoint_dir is None:
        baseline_seed = (FLAGS.fixed_eval_seed if FLAGS.fixed_eval_seed is not None
                         else FLAGS.seed)
        baseline_random_env = MachineMaintenanceEnv(
            num_machines=FLAGS.num_machines,
            horizon=FLAGS.horizon,
            reward_is_negative_cost=FLAGS.reward_is_negative_cost,
            seed=baseline_seed,
            env_name=FLAGS.env_name)
        baseline_threshold_env = MachineMaintenanceEnv(
            num_machines=FLAGS.num_machines,
            horizon=FLAGS.horizon,
            reward_is_negative_cost=FLAGS.reward_is_negative_cost,
            seed=baseline_seed,
            env_name=FLAGS.env_name)

        eval_start_time = time.perf_counter()
        baseline_stats['random_viable'] = evaluate_policy_fn(
            lambda obs: random_viable_action(obs, rng=baseline_random_env._rng, env_name=FLAGS.env_name),
            baseline_random_env,
            FLAGS.eval_episodes,
            discount=discount,
            reference_policy=reference_policy,
            extra_reference_policies=extra_reference_policies,
            env_name=FLAGS.env_name)
        baseline_stats['threshold'] = evaluate_policy_fn(
            lambda obs: threshold_policy(obs, env_name=FLAGS.env_name),
            baseline_threshold_env,
            FLAGS.eval_episodes,
            discount=discount,
            reference_policy=reference_policy,
            extra_reference_policies=extra_reference_policies,
            env_name=FLAGS.env_name)

        eval_wall_time_sec += time.perf_counter() - eval_start_time

        with open(os.path.join(FLAGS.save_dir, 'baseline_eval.json'),
                  'w',
                  encoding='utf-8') as f:
            json.dump(baseline_stats, f, indent=2)

    agent = BinaryLearner(FLAGS.seed,
                          env.observation_space.sample()[np.newaxis],
                          env.action_space.sample()[np.newaxis].astype(np.float32),
                          actor_lr=actor_lr,
                          value_lr=value_lr,
                          critic_lr=critic_lr,
                          hidden_dims=hidden_dims,
                          discount=discount,
                          tau=tau,
                          expectile=expectile,
                          temperature=temperature,
                          max_steps=FLAGS.max_steps,
                          opt_decay_schedule=opt_schedule)

    eval_history = []
    loss_history = []
    best_return = -np.inf
    best_step = None
    start_step = 0

    timing_json_path = os.path.join(FLAGS.save_dir, 'timing.json')
    eval_json_path = os.path.join(FLAGS.save_dir, f'{FLAGS.seed}_eval.json')
    loss_json_path = os.path.join(FLAGS.save_dir, f'{FLAGS.seed}_loss.json')
    best_checkpoint_path = os.path.join(FLAGS.save_dir, 'best_checkpoint.json')

    if FLAGS.resume_checkpoint_dir is not None:
        agent.load(FLAGS.resume_checkpoint_dir)
        start_step = (FLAGS.resume_step if FLAGS.resume_step is not None
                      else _infer_resume_step(FLAGS.resume_checkpoint_dir))

        if os.path.exists(eval_json_path):
            with open(eval_json_path, 'r', encoding='utf-8') as f:
                eval_history = json.load(f)
            eval_history = [item for item in eval_history if item['step'] <= start_step]
        if os.path.exists(loss_json_path):
            with open(loss_json_path, 'r', encoding='utf-8') as f:
                loss_history = json.load(f)
            loss_history = [item for item in loss_history if item['step'] <= start_step]
        if os.path.exists(best_checkpoint_path):
            with open(best_checkpoint_path, 'r', encoding='utf-8') as f:
                best_info = json.load(f)
            best_return = float(best_info.get('best_return', -np.inf))
            best_step = best_info.get('best_step')

    if custom_eval_steps is not None and 0 in custom_eval_steps and start_step == 0:
        if FLAGS.fixed_eval_seed is not None:
            env.seed(FLAGS.fixed_eval_seed)
        eval_start_time = time.perf_counter()
        eval_stats = evaluate(agent,
                               env,
                               FLAGS.eval_episodes,
                               discount=discount,
                               reference_policy=reference_policy,
                               extra_reference_policies=extra_reference_policies,
                               env_name=FLAGS.env_name)
        eval_wall_time_sec += time.perf_counter() - eval_start_time
        checkpoint_dir = _checkpoint_dir(FLAGS.save_dir, 0)
        agent.save(checkpoint_dir)
        current_eval = _build_eval_row(0, eval_stats, checkpoint_dir=checkpoint_dir)
        current_return = current_eval['return']
        if current_return > best_return:
            best_return = current_return
            best_step = 0
            current_eval['is_best_so_far'] = True
            best_dir = _best_checkpoint_dir(FLAGS.save_dir)
            if os.path.exists(best_dir):
                shutil.rmtree(best_dir)
            shutil.copytree(checkpoint_dir, best_dir)
        eval_history.append(current_eval)
        np.savetxt(os.path.join(FLAGS.save_dir, f'{FLAGS.seed}.txt'),
                   np.asarray([(item['step'], item['return'])
                               for item in eval_history],
                              dtype=np.float64),
                   fmt=['%d', '%.6f'])
        with open(eval_json_path, 'w', encoding='utf-8') as f:
            json.dump(eval_history, f, indent=2)
        with open(best_checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump({
                'best_step': best_step,
                'best_return': best_return,
                'best_checkpoint_dir': (
                    _best_checkpoint_dir(FLAGS.save_dir)
                    if os.path.exists(_best_checkpoint_dir(FLAGS.save_dir))
                    else None),
            }, f, indent=2)

    for i in tqdm.tqdm(range(start_step + 1, FLAGS.max_steps + 1),
                       smoothing=0.1,
                       disable=not FLAGS.tqdm):
        train_step_start = time.perf_counter()
        batch = dataset.sample(FLAGS.batch_size)
        update_info = agent.update(batch)
        train_wall_time_sec += time.perf_counter() - train_step_start

        if i % FLAGS.log_interval == 0:
            loss_entry = {'step': int(i)}
            for k, v in update_info.items():
                if np.ndim(v) == 0:
                    loss_entry[k] = float(v)
                else:
                    arr = np.asarray(v, dtype=np.float64)
                    loss_entry[k] = float(np.mean(arr))
                    loss_entry[f'{k}_std'] = float(np.std(arr))

            for k, v in update_info.items():
                if np.ndim(v) == 0:
                    summary_writer.add_scalar(f'training/{k}', float(v), i)
                else:
                    summary_writer.add_histogram(f'training/{k}',
                                                 np.asarray(v), i)
            summary_writer.flush()

            loss_history.append(loss_entry)
            with open(loss_json_path,
                      'w',
                      encoding='utf-8') as f:
                json.dump(loss_history, f, indent=2)

        should_eval = (i in custom_eval_steps) if custom_eval_steps is not None else (
            i % FLAGS.eval_interval == 0)
        if should_eval:
            if FLAGS.fixed_eval_seed is not None:
                env.seed(FLAGS.fixed_eval_seed)
            eval_start_time = time.perf_counter()
            eval_stats = evaluate(agent,
                                   env,
                                   FLAGS.eval_episodes,
                                   discount=discount,
                                   reference_policy=reference_policy,
                                   extra_reference_policies=extra_reference_policies,
                                   env_name=FLAGS.env_name)

            eval_wall_time_sec += time.perf_counter() - eval_start_time

            for k, v in eval_stats.items():
                if np.ndim(v) == 0:
                    summary_writer.add_scalar(f'evaluation/average_{k}s', float(v), i)
            summary_writer.flush()

            checkpoint_dir = _checkpoint_dir(FLAGS.save_dir, i)
            agent.save(checkpoint_dir)

            current_eval = _build_eval_row(i, eval_stats, checkpoint_dir=checkpoint_dir)
            current_return = current_eval['return']

            if current_return > best_return:
                best_return = current_return
                best_step = i
                current_eval['is_best_so_far'] = True
                best_dir = _best_checkpoint_dir(FLAGS.save_dir)
                if os.path.exists(best_dir):
                    shutil.rmtree(best_dir)
                shutil.copytree(checkpoint_dir, best_dir)

            eval_history.append(current_eval)

            np.savetxt(os.path.join(FLAGS.save_dir, f'{FLAGS.seed}.txt'),
                       np.asarray([(item['step'], item['return'])
                                   for item in eval_history],
                                  dtype=np.float64),
                       fmt=['%d', '%.6f'])

            with open(eval_json_path,
                      'w',
                      encoding='utf-8') as f:
                json.dump(eval_history, f, indent=2)

            with open(best_checkpoint_path,
                      'w',
                      encoding='utf-8') as f:
                json.dump({
                    'best_step': best_step,
                    'best_return': best_return,
                    'best_checkpoint_dir': (
                        _best_checkpoint_dir(FLAGS.save_dir)
                        if best_step is not None and
                        os.path.exists(_best_checkpoint_dir(FLAGS.save_dir))
                        else None),
                }, f, indent=2)


    total_wall_time_sec = time.perf_counter() - run_start_time
    completed_train_steps = max(0, FLAGS.max_steps - start_step)
    timing_payload = {
        'seed': int(FLAGS.seed),
        'start_step': int(start_step),
        'max_steps': int(FLAGS.max_steps),
        'completed_train_steps': int(completed_train_steps),
        'train_wall_time_sec': float(train_wall_time_sec),
        'eval_wall_time_sec': float(eval_wall_time_sec),
        'total_wall_time_sec': float(total_wall_time_sec),
        'sec_per_train_step': float(train_wall_time_sec / completed_train_steps) if completed_train_steps > 0 else float('nan'),
    }
    with open(timing_json_path, 'w', encoding='utf-8') as f:
        json.dump(timing_payload, f, indent=2)


if __name__ == '__main__':
    app.run(main)

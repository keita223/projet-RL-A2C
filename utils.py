import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pickle
import os
from pathlib import Path

sns.set_style("whitegrid")


def plot_training_curves(all_metrics, agent_names, save_path=None):
    """
    Trace les courbes d'entrainement agregees sur plusieurs seeds.
    Figure 2x2 : Evaluation Returns, Training Returns, Actor Loss, Critic Loss.
    La zone ombree montre la variabilite min/max entre les seeds.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown']

    for idx, (agent_name, metrics_list) in enumerate(zip(agent_names, all_metrics)):
        color = colors[idx % len(colors)]

        eval_returns_by_seed = []
        train_returns_by_seed = []
        actor_losses_by_seed = []
        critic_losses_by_seed = []

        for metrics in metrics_list:
            if len(metrics['eval_returns']) > 0:
                steps, returns = zip(*metrics['eval_returns'])
                eval_returns_by_seed.append(returns)

            if len(metrics['train_returns']) > 0:
                train_returns_by_seed.append(metrics['train_returns'])

            if len(metrics['actor_losses']) > 0:
                actor_losses_by_seed.append(metrics['actor_losses'])

            if len(metrics['critic_losses']) > 0:
                critic_losses_by_seed.append(metrics['critic_losses'])

        if len(eval_returns_by_seed) > 0:
            eval_array = np.array(eval_returns_by_seed)
            mean_eval = eval_array.mean(axis=0)
            min_eval = eval_array.min(axis=0)
            max_eval = eval_array.max(axis=0)

            axes[0, 0].plot(steps, mean_eval, label=agent_name, color=color, linewidth=2)
            axes[0, 0].fill_between(steps, min_eval, max_eval, alpha=0.2, color=color)

        if len(train_returns_by_seed) > 0:
            # Tronque toutes les seeds a la meme longueur avant de moyenner
            min_len = min(len(x) for x in train_returns_by_seed)
            train_array = np.array([x[:min_len] for x in train_returns_by_seed])
            mean_train = train_array.mean(axis=0)
            min_train = train_array.min(axis=0)
            max_train = train_array.max(axis=0)

            train_steps = metrics_list[0]['steps'][:min_len]
            axes[0, 1].plot(train_steps, mean_train, label=agent_name, color=color, linewidth=2)
            axes[0, 1].fill_between(train_steps, min_train, max_train, alpha=0.2, color=color)

        if len(actor_losses_by_seed) > 0:
            min_len = min(len(x) for x in actor_losses_by_seed)
            actor_array = np.array([x[:min_len] for x in actor_losses_by_seed])
            mean_actor = actor_array.mean(axis=0)

            loss_steps = metrics_list[0]['steps'][:min_len]
            axes[1, 0].plot(loss_steps, mean_actor, label=agent_name, color=color, linewidth=2)

        if len(critic_losses_by_seed) > 0:
            min_len = min(len(x) for x in critic_losses_by_seed)
            critic_array = np.array([x[:min_len] for x in critic_losses_by_seed])
            mean_critic = critic_array.mean(axis=0)

            axes[1, 1].plot(loss_steps, mean_critic, label=agent_name, color=color, linewidth=2)

    axes[0, 0].set_title('Evaluation Returns', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Environment Steps')
    axes[0, 0].set_ylabel('Average Return')
    axes[0, 0].legend(loc='best')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_title('Training Returns', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Environment Steps')
    axes[0, 1].set_ylabel('Average Return')
    axes[0, 1].legend(loc='best')
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_title('Actor Loss', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Environment Steps')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend(loc='best')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_title('Critic Loss', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Environment Steps')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend(loc='best')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_value_function_evolution(metrics_list, agent_name, save_path=None):
    """
    Trace l'evolution de V(s) pendant l'entrainement.
    Gauche : V(s) le long d'un episode a differents moments.
    Droite : valeur moyenne V(s) au cours du temps.
    """
    metrics = metrics_list[0] if isinstance(metrics_list, list) else metrics_list

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    if len(metrics['eval_value_trajectories']) > 0:
        colors = plt.cm.viridis(np.linspace(0, 1, len(metrics['eval_value_trajectories'])))

        for i, (step, values) in enumerate(metrics['eval_value_trajectories']):
            ax1.plot(values, alpha=0.7, label=f'{step:,} steps', color=colors[i], linewidth=2)

        ax1.set_title(f'{agent_name}: Value Function Over Episode', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Time Step in Episode')
        ax1.set_ylabel('V(s)')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)

        steps = [step for step, _ in metrics['eval_value_trajectories']]
        mean_values = [np.mean(values) for _, values in metrics['eval_value_trajectories']]

        ax2.plot(steps, mean_values, marker='o', markersize=8, linewidth=2, color='blue')
        ax2.set_title(f'{agent_name}: Mean Value Function', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Training Steps')
        ax2.set_ylabel('Mean V(s) Over Episode')
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_wall_clock_comparison(all_metrics, agent_names, save_path=None):
    """
    Trace les courbes d'apprentissage en fonction du temps reel (secondes).
    Permet de comparer l'efficacite reelle des agents (pas seulement les pas d'env).
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['blue', 'orange', 'green', 'red', 'purple']

    for idx, (agent_name, metrics_list) in enumerate(zip(agent_names, all_metrics)):
        color = colors[idx % len(colors)]
        wall_clock_data = []

        for metrics in metrics_list:
            if 'wall_clock_times' in metrics and len(metrics['eval_returns']) > 0:
                eval_steps = [step for step, _ in metrics['eval_returns']]
                eval_returns = [ret for _, ret in metrics['eval_returns']]

                wall_times = []
                for eval_step in eval_steps:
                    closest_idx = min(range(len(metrics['steps'])),
                                     key=lambda i: abs(metrics['steps'][i] - eval_step))
                    wall_times.append(metrics['wall_clock_times'][closest_idx])

                wall_clock_data.append((wall_times, eval_returns))

        if len(wall_clock_data) > 0:
            min_len = min(len(data[0]) for data in wall_clock_data)

            times_array = np.array([data[0][:min_len] for data in wall_clock_data])
            returns_array = np.array([data[1][:min_len] for data in wall_clock_data])

            mean_times = times_array.mean(axis=0)
            mean_returns = returns_array.mean(axis=0)
            min_returns = returns_array.min(axis=0)
            max_returns = returns_array.max(axis=0)

            ax.plot(mean_times, mean_returns, label=agent_name, color=color, linewidth=2)
            ax.fill_between(mean_times, min_returns, max_returns, alpha=0.2, color=color)

    ax.set_xlabel('Wall-Clock Time (seconds)', fontsize=12)
    ax.set_ylabel('Evaluation Return', fontsize=12)
    ax.set_title('Learning Efficiency: Environment Steps vs Wall-Clock Time',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_bootstrapping_comparison(correct_metrics, incorrect_metrics, save_path=None):
    """
    Compare bootstrap correct vs incorrect (Agent 0 vs Agent 0b).
    Gauche : retours d'evaluation. Droite : convergence de V(s).
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    for metrics_list, label, color in [
        (correct_metrics, 'Correct Bootstrap', 'blue'),
        (incorrect_metrics, 'Incorrect Bootstrap', 'red')
    ]:
        eval_returns = []
        for metrics in metrics_list:
            if len(metrics['eval_returns']) > 0:
                steps, returns = zip(*metrics['eval_returns'])
                eval_returns.append(returns)

        if len(eval_returns) > 0:
            eval_array = np.array(eval_returns)
            mean_eval = eval_array.mean(axis=0)
            min_eval = eval_array.min(axis=0)
            max_eval = eval_array.max(axis=0)

            axes[0].plot(steps, mean_eval, label=label, color=color, linewidth=2)
            axes[0].fill_between(steps, min_eval, max_eval, alpha=0.2, color=color)

    axes[0].set_title('Evaluation Returns: Correct vs Incorrect Bootstrapping',
                     fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Environment Steps')
    axes[0].set_ylabel('Average Return')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for metrics_list, label, color in [
        (correct_metrics, 'Correct', 'blue'),
        (incorrect_metrics, 'Incorrect', 'red')
    ]:
        metrics = metrics_list[0]
        if len(metrics['eval_value_trajectories']) > 0:
            steps = [step for step, _ in metrics['eval_value_trajectories']]
            mean_values = [np.mean(values) for _, values in metrics['eval_value_trajectories']]

            axes[1].plot(steps, mean_values, marker='o', label=label,
                        color=color, linewidth=2, markersize=6)

    axes[1].set_title('Value Function Convergence', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Training Steps')
    axes[1].set_ylabel('Mean V(s)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_individual_seeds(metrics_list, agent_name, seeds, save_dir=None):
    """
    Trace les resultats de chaque seed individuellement.
    Ligne du haut : Evaluation Returns. Ligne du bas : Training Returns.
    """
    n_seeds = len(metrics_list)
    fig, axes = plt.subplots(2, n_seeds, figsize=(6*n_seeds, 10))

    if n_seeds == 1:
        axes = axes.reshape(2, 1)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    for idx, (metrics, seed) in enumerate(zip(metrics_list, seeds)):
        color = colors[idx % len(colors)]

        ax_eval = axes[0, idx]

        if len(metrics['eval_returns']) > 0:
            eval_steps = [step for step, _ in metrics['eval_returns']]
            eval_returns = [ret for _, ret in metrics['eval_returns']]

            ax_eval.plot(eval_steps, eval_returns, 'o-', color=color,
                        linewidth=3, markersize=10, label=f'Seed {seed}')
            ax_eval.fill_between(eval_steps, 0, eval_returns, alpha=0.2, color=color)
            ax_eval.axhline(y=500, color='red', linestyle='--', linewidth=2,
                          alpha=0.7, label='Optimal (500)')

            final_return = eval_returns[-1]
            status = "GOOD" if final_return > 400 else "WEAK" if final_return > 200 else "FAILED"

            ax_eval.text(0.5, 0.95, f'Final: {final_return:.1f} {status}',
                        transform=ax_eval.transAxes,
                        fontsize=12, fontweight='bold', ha='center', va='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax_eval.set_xlabel('Training Steps', fontsize=11)
        ax_eval.set_ylabel('Evaluation Return', fontsize=11)
        ax_eval.set_title(f'{agent_name} - Seed {seed}\nEvaluation Returns',
                         fontsize=12, fontweight='bold')
        ax_eval.legend(fontsize=9)
        ax_eval.grid(True, alpha=0.3)
        ax_eval.set_ylim([0, 550])

        ax_train = axes[1, idx]

        if len(metrics['train_returns']) > 0:
            steps = metrics['steps'][:len(metrics['train_returns'])]
            train_returns = metrics['train_returns']

            ax_train.plot(steps, train_returns, alpha=0.3, linewidth=1,
                         color=color, label='Raw')

            if len(train_returns) > 20:
                window = min(50, len(train_returns) // 10)
                smoothed = np.convolve(train_returns, np.ones(window)/window, mode='valid')
                smoothed_steps = steps[window-1:len(smoothed)+window-1]
                ax_train.plot(smoothed_steps, smoothed, linewidth=3,
                            color=color, label=f'Smoothed (MA-{window})')

            ax_train.axhline(y=500, color='red', linestyle='--', linewidth=2,
                           alpha=0.7, label='Optimal')

        ax_train.set_xlabel('Training Steps', fontsize=11)
        ax_train.set_ylabel('Training Return', fontsize=11)
        ax_train.set_title(f'Training Returns (Smoothed)', fontsize=12, fontweight='bold')
        ax_train.legend(fontsize=9)
        ax_train.grid(True, alpha=0.3)
        ax_train.set_ylim([0, 550])

    plt.tight_layout()

    if save_dir:
        save_path = f"{save_dir}/{agent_name.lower().replace(' ', '_')}_individual_seeds.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

    print(f"\n{'='*70}")
    print(f"{agent_name} - INDIVIDUAL SEED RESULTS")
    print(f"{'='*70}")
    print(f"{'Seed':<8} {'Final Eval':<12} {'Mean Train':<12} {'Status':<10}")
    print(f"{'-'*70}")

    for seed, metrics in zip(seeds, metrics_list):
        if len(metrics['eval_returns']) > 0:
            final_eval = metrics['eval_returns'][-1][1]
            mean_train = np.mean(metrics['train_returns'][-50:]) if len(metrics['train_returns']) > 50 else 0

            if final_eval > 400:
                status = "GOOD"
            elif final_eval > 200:
                status = "WEAK"
            else:
                status = "FAILED"

            print(f"{seed:<8} {final_eval:<12.1f} {mean_train:<12.1f} {status:<10}")

    print(f"{'='*70}\n")


def plot_single_seed(metrics, agent_name, seed, save_dir=None):
    """
    Trace les 4 courbes pour une seed : Eval Returns, Train Returns, Actor Loss, Critic Loss.
    Utilise une moyenne mobile pour lisser les courbes bruitees.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    ax = axes[0, 0]
    if len(metrics['eval_returns']) > 0:
        eval_steps = [step for step, _ in metrics['eval_returns']]
        eval_returns = [ret for _, ret in metrics['eval_returns']]

        ax.plot(eval_steps, eval_returns, 'o-', color='#1f77b4', linewidth=3, markersize=10)
        ax.fill_between(eval_steps, 0, eval_returns, alpha=0.2, color='#1f77b4')
        ax.axhline(y=500, color='red', linestyle='--', linewidth=2, alpha=0.7)

        final_return = eval_returns[-1]
        if final_return > 400:
            status, color = "GOOD", 'green'
        elif final_return > 200:
            status, color = "WEAK", 'orange'
        else:
            status, color = "FAILED", 'red'

        ax.text(0.5, 0.95, f'Final: {final_return:.1f} {status}',
                transform=ax.transAxes, fontsize=14, fontweight='bold',
                ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.3,
                         edgecolor=color, linewidth=2))

    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Evaluation Return', fontsize=12)
    ax.set_title(f'Evaluation Returns (Greedy)', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 550])
    ax.axhline(y=500, color='red', linestyle='--', alpha=0.5, label='Optimal (500)')
    ax.legend(fontsize=10)

    ax = axes[0, 1]
    if len(metrics['train_returns']) > 0:
        steps = metrics['steps'][:len(metrics['train_returns'])]
        train_returns = metrics['train_returns']

        ax.plot(steps, train_returns, alpha=0.2, linewidth=1, color='#1f77b4', label='Raw')

        if len(train_returns) > 20:
            window = min(50, len(train_returns) // 10)
            smoothed = np.convolve(train_returns, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:len(smoothed)+window-1]
            ax.plot(smoothed_steps, smoothed, linewidth=3,
                   color='#1f77b4', label=f'Smoothed (MA-{window})')

        ax.axhline(y=500, color='red', linestyle='--', linewidth=2, alpha=0.7)

        recent_avg = np.mean(train_returns[-50:]) if len(train_returns) > 50 else np.mean(train_returns)
        ax.text(0.02, 0.98, f'Recent avg: {recent_avg:.1f}',
                transform=ax.transAxes, fontsize=11, ha='left', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Training Return', fontsize=12)
    ax.set_title(f'Training Returns (On-Policy)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 550])

    ax = axes[1, 0]
    if len(metrics['actor_losses']) > 0:
        steps = metrics['steps'][:len(metrics['actor_losses'])]
        actor_losses = metrics['actor_losses']

        ax.plot(steps, actor_losses, linewidth=2, color='#2ca02c', alpha=0.7)

        if len(actor_losses) > 100:
            window = min(50, len(actor_losses) // 20)
            smoothed = np.convolve(actor_losses, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:len(smoothed)+window-1]
            ax.plot(smoothed_steps, smoothed, linewidth=2, color='darkgreen', label='Smoothed')

    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Actor Loss', fontsize=12)
    ax.set_title(f'Actor Loss Evolution', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    if len(metrics['actor_losses']) > 0:
        ax.legend(fontsize=10)

    ax = axes[1, 1]
    if len(metrics['critic_losses']) > 0:
        steps = metrics['steps'][:len(metrics['critic_losses'])]
        critic_losses = metrics['critic_losses']

        ax.plot(steps, critic_losses, linewidth=2, color='#d62728', alpha=0.7)

        if len(critic_losses) > 100:
            window = min(50, len(critic_losses) // 20)
            smoothed = np.convolve(critic_losses, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:len(smoothed)+window-1]
            ax.plot(smoothed_steps, smoothed, linewidth=2, color='darkred', label='Smoothed')

        final_loss = critic_losses[-1]
        ax.text(0.98, 0.98, f'Final: {final_loss:.4f}',
                transform=ax.transAxes, fontsize=11, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Critic Loss', fontsize=12)
    ax.set_title(f'Critic Loss Evolution', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    if len(metrics['critic_losses']) > 0:
        ax.legend(fontsize=10)

    fig.suptitle(f'{agent_name} - Seed {seed}', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    if save_dir:
        save_path = f"{save_dir}/{agent_name.lower().replace(' ', '_')}_seed{seed}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

    print(f"\n{'='*70}")
    print(f"{agent_name} - SEED {seed} SUMMARY")
    print(f"{'='*70}")

    if len(metrics['eval_returns']) > 0:
        final_eval = metrics['eval_returns'][-1][1]
        print(f"Final Evaluation Return: {final_eval:.1f}")
        if final_eval > 400:
            print(f"Status: GOOD - Reached near-optimal performance")
        elif final_eval > 200:
            print(f"Status: WEAK - Suboptimal but learning")
        else:
            print(f"Status: FAILED - Poor performance")

    if len(metrics['train_returns']) > 50:
        print(f"Recent Training Return (last 50): {np.mean(metrics['train_returns'][-50:]):.1f}")

    if len(metrics['critic_losses']) > 0:
        print(f"Final Critic Loss: {metrics['critic_losses'][-1]:.4f}")

    if len(metrics['entropy']) > 0:
        print(f"Final Entropy: {metrics['entropy'][-1]:.3f}")

    print(f"{'='*70}\n")


def plot_agent_results(metrics, agent_name, seed, save_dir=None):
    """
    Trace les 4 courbes pour une seed individuelle apres entrainement.
    Identique a plot_single_seed avec un format de titre different.
    """
    fig_individual, axes = plt.subplots(2, 2, figsize=(15, 10))

    ax = axes[0, 0]
    color = '#1f77b4'

    if len(metrics['eval_returns']) > 0:
        eval_steps = [step for step, _ in metrics['eval_returns']]
        eval_returns = [ret for _, ret in metrics['eval_returns']]

        ax.plot(eval_steps, eval_returns, 'o-', color=color, linewidth=3, markersize=10)
        ax.fill_between(eval_steps, 0, eval_returns, alpha=0.2, color=color)
        ax.axhline(y=500, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Optimal (500)')

        final_return = eval_returns[-1]
        if final_return > 400:
            status, color_status = "GOOD", 'green'
        elif final_return > 200:
            status, color_status = "WEAK", 'orange'
        else:
            status, color_status = "FAILED", 'red'

        ax.text(0.5, 0.95, f'Final: {final_return:.1f} {status}',
                transform=ax.transAxes, fontsize=14, fontweight='bold',
                ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor=color_status, alpha=0.3,
                         edgecolor=color_status, linewidth=2))

        ax.set_xlabel('Environment Steps', fontsize=12)
        ax.set_ylabel('Evaluation Return', fontsize=12)
        ax.set_title(f'Evaluation Returns - Seed {seed}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 550])

    ax = axes[0, 1]
    if len(metrics['train_returns']) > 0:
        steps = metrics['steps'][:len(metrics['train_returns'])]
        train_returns = metrics['train_returns']

        ax.plot(steps, train_returns, alpha=0.2, linewidth=1, color=color, label='Raw')

        if len(train_returns) > 20:
            window = min(50, len(train_returns) // 10)
            smoothed = np.convolve(train_returns, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:len(smoothed)+window-1]
            ax.plot(smoothed_steps, smoothed, linewidth=3, color=color, label=f'Smoothed (MA-{window})')

        ax.axhline(y=500, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Optimal')

        ax.set_xlabel('Environment Steps', fontsize=12)
        ax.set_ylabel('Training Return', fontsize=12)
        ax.set_title(f'Training Returns - Seed {seed}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 550])

    ax = axes[1, 0]
    if len(metrics['actor_losses']) > 0:
        steps = metrics['steps'][:len(metrics['actor_losses'])]
        actor_losses = metrics['actor_losses']

        ax.plot(steps, actor_losses, alpha=0.3, linewidth=1, color='orange', label='Raw')

        if len(actor_losses) > 20:
            window = min(50, len(actor_losses) // 10)
            smoothed = np.convolve(actor_losses, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:len(smoothed)+window-1]
            ax.plot(smoothed_steps, smoothed, linewidth=3, color='orange', label='Smoothed')

        final_loss = actor_losses[-1]
        ax.text(0.98, 0.98, f'Final: {final_loss:.4f}',
                transform=ax.transAxes, fontsize=11, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.set_xlabel('Environment Steps', fontsize=12)
        ax.set_ylabel('Actor Loss', fontsize=12)
        ax.set_title(f'Actor Loss - Seed {seed}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    if len(metrics['critic_losses']) > 0:
        steps = metrics['steps'][:len(metrics['critic_losses'])]
        critic_losses = metrics['critic_losses']

        ax.plot(steps, critic_losses, alpha=0.3, linewidth=1, color='green', label='Raw')

        if len(critic_losses) > 20:
            window = min(50, len(critic_losses) // 10)
            smoothed = np.convolve(critic_losses, np.ones(window)/window, mode='valid')
            smoothed_steps = steps[window-1:len(smoothed)+window-1]
            ax.plot(smoothed_steps, smoothed, linewidth=3, color='green', label='Smoothed')

        final_loss = critic_losses[-1]
        ax.text(0.98, 0.98, f'Final: {final_loss:.4f}',
                transform=ax.transAxes, fontsize=11, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.set_xlabel('Environment Steps', fontsize=12)
        ax.set_ylabel('Critic Loss', fontsize=12)
        ax.set_title(f'Critic Loss - Seed {seed}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    fig_individual.suptitle(f'{agent_name} - Individual Seed {seed} Performance',
                            fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    if save_dir:
        save_path = f"{save_dir}/{agent_name.lower().replace(' ', '_')}_seed{seed}_individual.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

    print(f"\n{'='*70}")
    print(f"{agent_name} - SEED {seed} SUMMARY")
    print(f"{'='*70}")

    if len(metrics['eval_returns']) > 0:
        final_eval = metrics['eval_returns'][-1][1]
        print(f"Final Evaluation Return: {final_eval:.1f}")
        if final_eval > 400:
            print(f"Status: GOOD - Reached near-optimal performance")
        elif final_eval > 200:
            print(f"Status: WEAK - Suboptimal but learning")
        else:
            print(f"Status: FAILED - Poor performance")

    if len(metrics['train_returns']) > 50:
        print(f"Recent Training Return (last 50): {np.mean(metrics['train_returns'][-50:]):.1f}")

    if len(metrics['actor_losses']) > 0:
        print(f"Final Actor Loss: {metrics['actor_losses'][-1]:.4f}")

    if len(metrics['critic_losses']) > 0:
        print(f"Final Critic Loss: {metrics['critic_losses'][-1]:.4f}")

    if len(metrics['entropy']) > 0:
        print(f"Final Entropy: {metrics['entropy'][-1]:.3f}")

    print(f"{'='*70}\n")


def save_metrics(metrics, filename):
    """Sauvegarde les metriques dans un fichier .pkl (format binaire pickle)."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'wb') as f:
        pickle.dump(metrics, f)
    print(f"Metrics saved to {filename}")


def load_metrics(filename):
    """Charge les metriques depuis un fichier .pkl."""
    with open(filename, 'rb') as f:
        metrics = pickle.load(f)
    print(f"Metrics loaded from {filename}")
    return metrics


def load_or_download_pkl_files(agent_name, config, seeds, save_dir="a2c_experiments"):
    """Charge les fichiers .pkl sauvegardes pour un agent (evite de re-entrainer)."""
    metrics_list = []
    missing_seeds = []

    for seed in seeds:
        pkl_file = f"{save_dir}/{agent_name}_seed{seed}.pkl"

        if os.path.exists(pkl_file):
            try:
                metrics = load_metrics(pkl_file)
                metrics_list.append(metrics)
            except Exception as e:
                print(f"Error loading {pkl_file}: {e}")
                missing_seeds.append(seed)
        else:
            print(f"File not found: {pkl_file}")
            missing_seeds.append(seed)

    if missing_seeds:
        print(f"Missing files for seeds: {missing_seeds}")
    elif len(metrics_list) == len(seeds):
        print(f"Successfully loaded all {len(metrics_list)} seeds for {agent_name}!")

    return metrics_list


def load_agent_metrics(agent_name, seeds, save_dir="a2c_experiments"):
    """
    Charge toutes les metriques d'un agent (seeds individuelles + agregees).
    Retourne (metrics_list, all_seeds_metrics).
    """
    metrics_list = []
    all_seeds_metrics = None

    for seed in seeds:
        pkl_file = f"{save_dir}/{agent_name}_seed{seed}.pkl"
        if os.path.exists(pkl_file):
            try:
                metrics = load_metrics(pkl_file)
                metrics_list.append(metrics)
            except Exception as e:
                print(f"Error loading {pkl_file}: {e}")

    agg_file = f"{save_dir}/{agent_name}_all_seeds.pkl"
    if os.path.exists(agg_file):
        try:
            all_seeds_metrics = load_metrics(agg_file)
        except Exception as e:
            print(f"Error loading {agg_file}: {e}")

    return metrics_list, all_seeds_metrics

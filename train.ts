// Comprehensive training script for PPO agent on Swimmer-v5
import {
    actions,
    Frames,
    Logging,
    SyncConcept,
    Vars,
} from "./engine/mod.ts";

import { EnvironmentConcept } from "./concepts/Environment.ts";
import { AgentConcept } from "./concepts/Agent.ts";
import { TrainingConcept } from "./concepts/Training.ts";
import { LoggingConcept } from "./concepts/Logging.ts";

// Training configuration
interface TrainingConfig {
    total_episodes: number;
    max_steps_per_episode: number;
    update_frequency: number; // Update policy every N episodes
    save_frequency: number; // Save model every N episodes
    evaluation_frequency: number; // Evaluate every N episodes
    model_save_path: string;
    results_dir: string;
}

const DEFAULT_CONFIG: TrainingConfig = {
    total_episodes: 1000,
    max_steps_per_episode: 1000,
    update_frequency: 10, // Update every 10 episodes
    save_frequency: 100, // Save every 100 episodes
    evaluation_frequency: 50, // Evaluate every 50 episodes
    model_save_path: "./models/ppo_swimmer.json",
    results_dir: "./results"
};

// Create sync engine and register concepts
const Sync = new SyncConcept();
Sync.logging = Logging.OFF; // Turn off sync logging for training

const concepts = {
    Environment: new EnvironmentConcept(),
    Agent: new AgentConcept(),
    Training: new TrainingConcept(),
    Logging: new LoggingConcept(),
};

const { Environment, Agent, Training, Logging: LoggingInst } = Sync.instrument(concepts);

// Simple synchronizations for training
const StoreExperienceSync = ({ 
    episode, 
    obs, 
    action, 
    agent, 
    reward, 
    next_obs, 
    done,
    log_prob,
    value
}: Vars) => ({
    when: actions(
        [Environment.step, { episode, action }, { episode, obs: next_obs, reward, done, info: Symbol("info") }],
        [Agent.select_action, { agent, obs }, { agent, action, log_prob, value }],
    ),
    then: actions(
        [Agent.store_experience, { agent, obs, action, reward, next_obs, done, log_prob, value }],
    ),
});

Sync.register({ StoreExperienceSync });

async function runEpisode(
    environmentId: string, 
    agentId: string, 
    maxSteps: number
): Promise<{ totalReward: number; episodeLength: number; }> {
    // Reset environment
    const resetResult = await Environment.reset({ episode: environmentId });
    if ("error" in resetResult) {
        throw new Error(`Reset failed: ${resetResult.error}`);
    }

    let currentObs = resetResult.obs;
    let totalReward = 0;
    let stepCount = 0;
    let done = false;

    while (!done && stepCount < maxSteps) {
        // Agent selects action
        const actionResult = await Agent.select_action({ 
            agent: agentId, 
            obs: currentObs 
        });
        if ("error" in actionResult) {
            throw new Error(`Action selection failed: ${actionResult.error}`);
        }

        // Step environment
        const stepResult = await Environment.step({ 
            episode: environmentId, 
            action: actionResult.action 
        });
        if ("error" in stepResult) {
            throw new Error(`Environment step failed: ${stepResult.error}`);
        }

        // Store experience (handled by synchronization)
        await Agent.store_experience({
            agent: agentId,
            obs: currentObs,
            action: actionResult.action,
            reward: stepResult.reward,
            next_obs: stepResult.obs,
            done: stepResult.done,
            log_prob: actionResult.log_prob,
            value: actionResult.value
        });

        totalReward += stepResult.reward;
        stepCount += 1;
        currentObs = stepResult.obs;
        done = stepResult.done;
    }

    return { totalReward, episodeLength: stepCount };
}

async function evaluateAgent(
    environmentId: string, 
    agentId: string, 
    numEpisodes: number = 5
): Promise<{ avgReward: number; stdReward: number }> {
    const rewards: number[] = [];
    
    for (let i = 0; i < numEpisodes; i++) {
        const { totalReward } = await runEpisode(environmentId, agentId, 1000);
        rewards.push(totalReward);
    }
    
    const avgReward = rewards.reduce((sum, r) => sum + r, 0) / rewards.length;
    const variance = rewards.reduce((sum, r) => sum + (r - avgReward) ** 2, 0) / rewards.length;
    const stdReward = Math.sqrt(variance);
    
    return { avgReward, stdReward };
}

async function trainAgent(config: TrainingConfig = DEFAULT_CONFIG): Promise<void> {
    console.log("🏊‍♂️ Starting PPO Training on Swimmer-v5\n");
    console.log("Configuration:");
    console.log(`  Episodes: ${config.total_episodes}`);
    console.log(`  Max steps per episode: ${config.max_steps_per_episode}`);
    console.log(`  Update frequency: ${config.update_frequency} episodes`);
    console.log(`  Save frequency: ${config.save_frequency} episodes`);
    console.log(`  Evaluation frequency: ${config.evaluation_frequency} episodes\n`);

    // Create environment (no rendering during training to avoid flickering)
    console.log("Creating environment...");
    const envResult = await Environment.create({ 
        environment: "Swimmer-v5", 
        render_mode: "rgb_array"  // Use rgb_array during training
    });
    if ("error" in envResult) {
        throw new Error(`Environment creation failed: ${envResult.error}`);
    }
    const environmentId = envResult.episode;
    console.log("✅ Environment created");

    // Create PPO agent
    console.log("Creating PPO agent...");
    const agentResult = await Agent.create({ agent: "ppo_agent", policy_type: "ppo" });
    if ("error" in agentResult) {
        throw new Error(`Agent creation failed: ${agentResult.error}`);
    }
    const agentId = "ppo_agent";
    console.log("✅ PPO agent created");

    // Create logger
    console.log("Setting up logging...");
    const loggerResult = await LoggingInst.create_logger({
        logger: "training_logger",
        output_dir: config.results_dir,
        session: "ppo_training"
    });
    if ("error" in loggerResult) {
        throw new Error(`Logger creation failed: ${loggerResult.error}`);
    }
    const loggerId = "training_logger";
    console.log("✅ Logger created\n");

    let bestReward = Number.NEGATIVE_INFINITY;
    const recentRewards: number[] = [];

    // Training loop
    for (let episode = 1; episode <= config.total_episodes; episode++) {
        const episodeStart = Date.now();
        
        // Run episode
        const { totalReward, episodeLength } = await runEpisode(
            environmentId, 
            agentId, 
            config.max_steps_per_episode
        );

        recentRewards.push(totalReward);
        if (recentRewards.length > 100) {
            recentRewards.shift(); // Keep only last 100 episodes
        }

        // Update policy if enough episodes have passed
        let policyLoss = 0;
        let valueLoss = 0;
        if (episode % config.update_frequency === 0) {
            const updateResult = await Agent.update_policy({ agent: agentId });
            if ("error" in updateResult) {
                console.warn(`⚠️  Policy update failed: ${updateResult.error}`);
            } else if ("policy_loss" in updateResult && updateResult.policy_loss !== undefined) {
                policyLoss = updateResult.policy_loss;
                valueLoss = updateResult.value_loss || 0;
            }
        }

        // Log episode
        await LoggingInst.log_episode({
            logger: loggerId,
            episode,
            reward: totalReward,
            loss: policyLoss
        });

        // Print progress
        const avgRecentReward = recentRewards.reduce((sum, r) => sum + r, 0) / recentRewards.length;
        const episodeTime = Date.now() - episodeStart;
        
        if (episode % 10 === 0 || episode <= 10) {
            console.log(
                `Episode ${episode.toString().padStart(4)}: ` +
                `Reward: ${totalReward.toFixed(2).padStart(7)} | ` +
                `Avg100: ${avgRecentReward.toFixed(2).padStart(7)} | ` +
                `Steps: ${episodeLength.toString().padStart(4)} | ` +
                `Time: ${episodeTime}ms`
            );
        }

        // Update best reward and save model
        if (totalReward > bestReward) {
            bestReward = totalReward;
            if (episode > 10) { // Only save after some initial episodes
                try {
                    await Agent.save_model({ agent: agentId, path: config.model_save_path });
                    console.log(`💾 New best model saved! Reward: ${bestReward.toFixed(2)}`);
                } catch (error) {
                    console.warn(`⚠️  Failed to save model: ${error}`);
                }
            }
        }

        // Periodic evaluation
        if (episode % config.evaluation_frequency === 0) {
            console.log("\n🔍 Running evaluation...");
            try {
                const evalResult = await evaluateAgent(environmentId, agentId, 5);
                console.log(
                    `Evaluation (5 episodes): ` +
                    `Avg: ${evalResult.avgReward.toFixed(2)} ± ${evalResult.stdReward.toFixed(2)}\n`
                );
            } catch (error) {
                console.warn(`⚠️  Evaluation failed: ${error}\n`);
            }
        }

        // Periodic saves
        if (episode % config.save_frequency === 0) {
            try {
                const checkpointPath = `${config.model_save_path.replace('.json', '')}_ep${episode}.json`;
                await Agent.save_model({ agent: agentId, path: checkpointPath });
                console.log(`💾 Checkpoint saved: episode ${episode}`);
            } catch (error) {
                console.warn(`⚠️  Failed to save checkpoint: ${error}`);
            }
        }
    }

    console.log("\n🎉 Training completed!");
    console.log(`Best reward achieved: ${bestReward.toFixed(2)}`);
    
    // Generate final plots
    console.log("📊 Generating training plots...");
    try {
        await LoggingInst.save_plot({ logger: loggerId, plot_type: "combined" });
        console.log("✅ Training plots saved");
    } catch (error) {
        console.warn(`⚠️  Failed to generate plots: ${error}`);
    }

    // Final evaluation
    console.log("\n🔍 Final evaluation (10 episodes)...");
    try {
        const finalEval = await evaluateAgent(environmentId, agentId, 10);
        console.log(
            `Final performance: ${finalEval.avgReward.toFixed(2)} ± ${finalEval.stdReward.toFixed(2)}`
        );
    } catch (error) {
        console.warn(`⚠️  Final evaluation failed: ${error}`);
    }

    console.log("\n📁 Results saved to:", config.results_dir);
    console.log("🏆 Training session complete!");
}

// Main function
async function main() {
    const args = Deno.args;
    
    // Parse command line arguments for configuration
    const config = { ...DEFAULT_CONFIG };
    
    for (let i = 0; i < args.length; i += 2) {
        const key = args[i]?.replace('--', '');
        const value = args[i + 1];
        
        if (key && value) {
            switch (key) {
                case 'episodes':
                    config.total_episodes = parseInt(value);
                    break;
                case 'max-steps':
                    config.max_steps_per_episode = parseInt(value);
                    break;
                case 'update-freq':
                    config.update_frequency = parseInt(value);
                    break;
                case 'save-freq':
                    config.save_frequency = parseInt(value);
                    break;
                case 'model-path':
                    config.model_save_path = value;
                    break;
                case 'results-dir':
                    config.results_dir = value;
                    break;
            }
        }
    }

    try {
        await trainAgent(config);
    } catch (error) {
        console.error("❌ Training failed:", error);
        Deno.exit(1);
    }
}

if (import.meta.main) {
    await main();
}

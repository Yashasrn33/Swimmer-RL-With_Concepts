// Evaluation script for trained PPO agent
import {
    actions,
    Logging,
    SyncConcept,
    Vars,
} from "./engine/mod.ts";

import { EnvironmentConcept } from "./concepts/Environment.ts";
import { AgentConcept } from "./concepts/Agent.ts";

interface EvaluationConfig {
    model_path: string;
    num_episodes: number;
    max_steps_per_episode: number;
    render: boolean;
    save_video: boolean;
}

const DEFAULT_CONFIG: EvaluationConfig = {
    model_path: "./models/ppo_swimmer.json",
    num_episodes: 10,
    max_steps_per_episode: 1000,
    render: true,
    save_video: false
};

// Create sync engine and register concepts
const Sync = new SyncConcept();
Sync.logging = Logging.OFF; // Turn off logging for evaluation

const concepts = {
    Environment: new EnvironmentConcept(),
    Agent: new AgentConcept(),
};

const { Environment, Agent } = Sync.instrument(concepts);

async function evaluateEpisode(
    environmentId: string, 
    agentId: string, 
    maxSteps: number,
    render: boolean = false
): Promise<{ totalReward: number; episodeLength: number; trajectory: { obs: number[]; action: number[]; reward: number }[] }> {
    // Reset environment
    const resetResult = await Environment.reset({ episode: environmentId });
    if ("error" in resetResult) {
        throw new Error(`Reset failed: ${resetResult.error}`);
    }

    let currentObs = resetResult.obs;
    let totalReward = 0;
    let stepCount = 0;
    let done = false;
    const trajectory: { obs: number[]; action: number[]; reward: number }[] = [];

    while (!done && stepCount < maxSteps) {
        // Agent selects action
        const actionResult = await Agent.select_action({ 
            agent: agentId, 
            obs: currentObs 
        });
        if ("error" in actionResult) {
            throw new Error(`Action selection failed: ${actionResult.error}`);
        }

        // Record step for trajectory
        trajectory.push({
            obs: [...currentObs],
            action: [...actionResult.action],
            reward: 0 // Will be filled after step
        });

        // Step environment
        const stepResult = await Environment.step({ 
            episode: environmentId, 
            action: actionResult.action 
        });
        if ("error" in stepResult) {
            throw new Error(`Environment step failed: ${stepResult.error}`);
        }

        // Update trajectory with reward
        trajectory[trajectory.length - 1].reward = stepResult.reward;

        totalReward += stepResult.reward;
        stepCount += 1;
        currentObs = stepResult.obs;
        done = stepResult.done;

        // Only render occasionally to avoid flickering
        if (render && stepCount % 10 === 0) {
            await Environment.render({ episode: environmentId });
            // Small delay for visualization
            await new Promise(resolve => setTimeout(resolve, 100));
        }
    }

    return { totalReward, episodeLength: stepCount, trajectory };
}

async function runEvaluation(config: EvaluationConfig): Promise<void> {
    console.log("🔍 Starting Model Evaluation\n");
    console.log("Configuration:");
    console.log(`  Model path: ${config.model_path}`);
    console.log(`  Episodes: ${config.num_episodes}`);
    console.log(`  Max steps per episode: ${config.max_steps_per_episode}`);
    console.log(`  Render: ${config.render}`);
    console.log(`  Save video: ${config.save_video}\n`);

    // Create environment with appropriate render mode
    console.log("Creating environment...");
    const envResult = await Environment.create({ 
        environment: "Swimmer-v5",
        render_mode: config.render ? "human" : "rgb_array"
    });
    if ("error" in envResult) {
        throw new Error(`Environment creation failed: ${envResult.error}`);
    }
    const environmentId = envResult.episode;
    console.log("✅ Environment created");

    // Create agent
    console.log("Creating agent...");
    const agentResult = await Agent.create({ agent: "eval_agent", policy_type: "ppo" });
    if ("error" in agentResult) {
        throw new Error(`Agent creation failed: ${agentResult.error}`);
    }
    const agentId = "eval_agent";
    console.log("✅ Agent created");

    // Load trained model
    console.log(`Loading model from ${config.model_path}...`);
    try {
        const loadResult = await Agent.load_model({ agent: agentId, path: config.model_path });
        if ("error" in loadResult) {
            throw new Error(`Model loading failed: ${loadResult.error}`);
        }
        console.log("✅ Model loaded successfully\n");
    } catch (error) {
        console.warn(`⚠️  Failed to load model, using random agent: ${error}\n`);
    }

    // Run evaluation episodes
    const rewards: number[] = [];
    const episodeLengths: number[] = [];
    let totalSteps = 0;

    console.log("Running evaluation episodes...\n");

    for (let episode = 1; episode <= config.num_episodes; episode++) {
        const episodeStart = Date.now();
        
        console.log(`Episode ${episode}/${config.num_episodes}:`);
        
        const { totalReward, episodeLength } = await evaluateEpisode(
            environmentId,
            agentId,
            config.max_steps_per_episode,
            config.render
        );

        rewards.push(totalReward);
        episodeLengths.push(episodeLength);
        totalSteps += episodeLength;

        const episodeTime = Date.now() - episodeStart;
        
        console.log(
            `  Reward: ${totalReward.toFixed(3).padStart(8)} | ` +
            `Steps: ${episodeLength.toString().padStart(4)} | ` +
            `Time: ${(episodeTime / 1000).toFixed(1)}s`
        );
    }

    // Calculate statistics
    const avgReward = rewards.reduce((sum, r) => sum + r, 0) / rewards.length;
    const minReward = Math.min(...rewards);
    const maxReward = Math.max(...rewards);
    const stdReward = Math.sqrt(
        rewards.reduce((sum, r) => sum + (r - avgReward) ** 2, 0) / rewards.length
    );

    const avgLength = episodeLengths.reduce((sum, l) => sum + l, 0) / episodeLengths.length;
    const minLength = Math.min(...episodeLengths);
    const maxLength = Math.max(...episodeLengths);

    // Print results
    console.log("\n" + "=".repeat(60));
    console.log("📊 EVALUATION RESULTS");
    console.log("=".repeat(60));
    console.log("\nReward Statistics:");
    console.log(`  Average:  ${avgReward.toFixed(3)} ± ${stdReward.toFixed(3)}`);
    console.log(`  Range:    ${minReward.toFixed(3)} to ${maxReward.toFixed(3)}`);
    console.log(`  Episodes: ${config.num_episodes}`);

    console.log("\nEpisode Length Statistics:");
    console.log(`  Average:  ${avgLength.toFixed(1)} steps`);
    console.log(`  Range:    ${minLength} to ${maxLength} steps`);
    console.log(`  Total:    ${totalSteps} steps`);

    console.log("\nReward Distribution:");
    const bins = [
        { min: Number.NEGATIVE_INFINITY, max: -10, label: "< -10" },
        { min: -10, max: -5, label: "-10 to -5" },
        { min: -5, max: 0, label: "-5 to 0" },
        { min: 0, max: 5, label: "0 to 5" },
        { min: 5, max: 10, label: "5 to 10" },
        { min: 10, max: Number.POSITIVE_INFINITY, label: "> 10" }
    ];

    for (const bin of bins) {
        const count = rewards.filter(r => r >= bin.min && r < bin.max).length;
        const percentage = (count / rewards.length * 100).toFixed(1);
        const bar = "█".repeat(Math.floor(count / rewards.length * 20));
        console.log(`  ${bin.label.padEnd(10)}: ${count.toString().padStart(2)} (${percentage.padStart(4)}%) ${bar}`);
    }

    // Performance assessment
    console.log("\n🎯 Performance Assessment:");
    if (avgReward > 5) {
        console.log("🏆 Excellent! Agent has learned to swim efficiently.");
    } else if (avgReward > 0) {
        console.log("✅ Good! Agent shows positive progress.");
    } else if (avgReward > -5) {
        console.log("🔄 Fair. Agent is learning but needs more training.");
    } else {
        console.log("⚠️  Poor. Agent needs significant improvement.");
    }

    if (avgLength > 800) {
        console.log("🏃‍♂️ Agent completes long episodes (good endurance).");
    } else if (avgLength < 200) {
        console.log("⏱️  Agent completes episodes quickly (might be terminating early).");
    }

    console.log("\n" + "=".repeat(60));
    console.log("🎬 Evaluation complete!");
    
    if (config.render) {
        console.log("💡 You should have seen the agent swimming in the rendered environment.");
    }
}

async function main() {
    const args = Deno.args;
    
    // Parse command line arguments
    const config = { ...DEFAULT_CONFIG };
    
    for (let i = 0; i < args.length; i += 2) {
        const key = args[i]?.replace('--', '');
        const value = args[i + 1];
        
        if (key && value) {
            switch (key) {
                case 'model':
                    config.model_path = value;
                    break;
                case 'episodes':
                    config.num_episodes = parseInt(value);
                    break;
                case 'max-steps':
                    config.max_steps_per_episode = parseInt(value);
                    break;
                case 'render':
                    config.render = value.toLowerCase() === 'true';
                    break;
                case 'video':
                    config.save_video = value.toLowerCase() === 'true';
                    break;
            }
        }
    }

    // Handle flags without values
    if (args.includes('--no-render')) {
        config.render = false;
    }

    try {
        await runEvaluation(config);
    } catch (error) {
        console.error("❌ Evaluation failed:", error);
        Deno.exit(1);
    }
}

if (import.meta.main) {
    await main();
}

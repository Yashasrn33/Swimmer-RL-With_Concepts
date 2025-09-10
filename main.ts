// Main script to demonstrate the RL system with concept design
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

// Create new Sync engine
const Sync = new SyncConcept();
Sync.logging = Logging.TRACE;

// Register concepts
const concepts = {
    Environment: new EnvironmentConcept(),
    Agent: new AgentConcept(),
    Training: new TrainingConcept(),
    Logging: new LoggingConcept(),
};

// All concepts must be instrumented to be reactive and used in a sync
const { Environment, Agent, Training, Logging: LoggingInst } = Sync.instrument(concepts);

// Synchronizations to coordinate the RL training

// When an episode starts, reset the environment
const ResetEnvironmentOnEpisodeStart = ({ episode, obs }: Vars) => ({
    when: actions(
        [Training.run_episode, {}, { episode, trajectory: Symbol("trajectory"), episode_reward: Symbol("episode_reward"), episode_length: Symbol("episode_length") }],
    ),
    then: actions(
        [Environment.reset, { episode }],
    ),
});

// When environment is reset, agent can start taking actions
const AgentActOnReset = ({ episode, obs, agent, action }: Vars) => ({
    when: actions(
        [Environment.reset, { episode }, { episode, obs }],
        [Agent.select_action, { agent, obs }, { agent, action }],
    ),
    then: actions(
        [Environment.step, { episode, action }],
    ),
});

// When step is taken, store experience and continue or end episode
const StoreExperience = ({ 
    episode, 
    obs, 
    action, 
    agent, 
    reward, 
    next_obs, 
    done 
}: Vars) => ({
    when: actions(
        [Environment.step, { episode, action }, { episode, obs: next_obs, reward, done, info: Symbol("info") }],
        [Agent.select_action, { agent, obs }, { agent, action }],
    ),
    then: actions(
        [Agent.store_experience, { agent, obs, action, reward, next_obs, done }],
    ),
});

// Register synchronizations
const syncs = { 
    ResetEnvironmentOnEpisodeStart, 
    AgentActOnReset, 
    StoreExperience 
};
Sync.register(syncs);

// Main function to run the demo
async function main() {
    console.log("🏊‍♂️ Starting Swimmer RL Demo...\n");

    try {
        // Create environment with visual rendering to see the swimmer
        console.log("Creating Swimmer-v5 environment...");
        const envResult = await Environment.create({ 
            environment: "Swimmer-v5", 
            render_mode: "human"  // Enable visual rendering to see the swimmer
        });
        if ("error" in envResult) {
            console.error("❌ Failed to create environment:", envResult.error);
            console.log("\n💡 Make sure you have gymnasium installed:");
            console.log("pip install gymnasium[mujoco]");
            return;
        }
        const { episode, obs } = envResult;
        console.log(`✅ Environment created with episode ID: ${episode}`);
        console.log(`📊 Initial observation shape: ${obs.length}`);

        // Create PPO agent
        console.log("\nCreating PPO agent...");
        const agentResult = await Agent.create({ agent: "ppo_agent", policy_type: "ppo" });
        if ("error" in agentResult) {
            console.error("❌ Failed to create agent:", agentResult.error);
            return;
        }
        console.log("✅ PPO agent created");

        // Create training session
        console.log("\nStarting training session...");
        const sessionResult = await Training.start_session({
            session: "demo_session",
            agent: "ppo_agent",
            environment: "Swimmer-v5",
            total_episodes: 1
        });
        if ("error" in sessionResult) {
            console.error("❌ Failed to start session:", sessionResult.error);
            return;
        }
        console.log("✅ Training session started");

        // Create logger
        console.log("\nSetting up logging...");
        const loggerResult = await LoggingInst.create_logger({
            logger: "demo_logger",
            output_dir: "./results",
            session: "demo_session"
        });
        if ("error" in loggerResult) {
            console.error("❌ Failed to create logger:", loggerResult.error);
            return;
        }
        console.log("✅ Logger created");

        // Run a single episode manually to demonstrate
        console.log("\n🎮 Running episode with PPO agent...");
        console.log("🎯 This will run for up to 500 steps to see good swimming behavior");
        let total_reward = 0;
        let step_count = 0;
        const max_steps = 500; // Extended for better demonstration

        // Reset environment to start
        const resetResult = await Environment.reset({ episode });
        if ("error" in resetResult) {
            console.error("❌ Failed to reset environment:", resetResult.error);
            return;
        }
        
        let current_obs = resetResult.obs;
        let done = false;

        while (!done && step_count < max_steps) {
            // Agent selects action
            const actionResult = await Agent.select_action({ 
                agent: "ppo_agent", 
                obs: current_obs 
            });
            if ("error" in actionResult) {
                console.error("❌ Failed to select action:", actionResult.error);
                break;
            }

            // Step environment
            const stepResult = await Environment.step({ 
                episode, 
                action: actionResult.action 
            });
            if ("error" in stepResult) {
                console.error("❌ Failed to step environment:", stepResult.error);
                break;
            }

            // Store experience with PPO metadata
            await Agent.store_experience({
                agent: "ppo_agent",
                obs: current_obs,
                action: actionResult.action,
                reward: stepResult.reward,
                next_obs: stepResult.obs,
                done: stepResult.done,
                log_prob: actionResult.log_prob,
                value: actionResult.value
            });

            total_reward += stepResult.reward;
            step_count += 1;
            current_obs = stepResult.obs;
            done = stepResult.done;

            // Render every 5 steps for better visual feedback
            if (step_count % 5 === 0) {
                await Environment.render({ episode });
            }
            
            // Progress reporting every 25 steps
            if (step_count % 25 === 0) {
                console.log(`  Step ${step_count}/${max_steps}: reward = ${stepResult.reward.toFixed(3)}, total = ${total_reward.toFixed(3)}`);
                console.log(`    Average reward per step: ${(total_reward / step_count).toFixed(3)}`);
            }
        }

        console.log(`\n📈 Episode completed!`);
        console.log(`  Total steps: ${step_count}/${max_steps}`);
        console.log(`  Total reward: ${total_reward.toFixed(3)}`);
        console.log(`  Average reward per step: ${(total_reward / step_count).toFixed(3)}`);
        
        // Explain why the episode ended
        if (done) {
            console.log(`  🚩 Episode terminated by environment (done=true)`);
            console.log(`     This is normal - Swimmer-v5 may terminate for various reasons`);
        } else if (step_count >= max_steps) {
            console.log(`  ⏰ Episode reached maximum step limit (${max_steps})`);
        } else {
            console.log(`  🛑 Episode stopped for unknown reason`);
        }

        // Log the episode
        await LoggingInst.log_episode({
            logger: "demo_logger",
            episode: 1,
            reward: total_reward,
            loss: 0 // No loss for random agent
        });

        console.log("\n✅ Demo completed successfully!");
        console.log("📁 Check ./results/ for logged data");

    } catch (error) {
        console.error("❌ Demo failed:", error);
    }
}

// Run the demo
if (import.meta.main) {
    await main();
}

// Demo with user-controlled visual rendering
import {
    Logging,
    SyncConcept,
} from "./engine/mod.ts";

import { EnvironmentConcept } from "./concepts/Environment.ts";
import { AgentConcept } from "./concepts/Agent.ts";

async function askUser(question: string): Promise<string> {
    console.log(question);
    const buf = new Uint8Array(1024);
    const n = await Deno.stdin.read(buf) ?? 0;
    return new TextDecoder().decode(buf.subarray(0, n)).trim();
}

async function main() {
    console.log("🏊‍♂️ Interactive Swimmer Demo\n");
    
    // Ask user about rendering preference
    const renderChoice = await askUser("Do you want visual rendering? (y/n): ");
    const enableRendering = renderChoice.toLowerCase().startsWith('y');
    
    console.log(enableRendering ? 
        "📺 Visual rendering enabled - window will appear" : 
        "⚡ Fast mode - no visual display");

    const Sync = new SyncConcept();
    Sync.logging = Logging.OFF;

    const concepts = {
        Environment: new EnvironmentConcept(),
        Agent: new AgentConcept(),
    };

    const { Environment, Agent } = Sync.instrument(concepts);

    try {
        // Create environment with user's choice
        console.log("\nCreating environment...");
        const envResult = await Environment.create({ 
            environment: "Swimmer-v5", 
            render_mode: enableRendering ? "human" : "rgb_array"
        });
        
        if ("error" in envResult) {
            console.error("❌ Failed to create environment:", envResult.error);
            return;
        }
        
        const { episode, obs } = envResult;
        console.log("✅ Environment created");

        // Create agent
        const agentResult = await Agent.create({ agent: "demo_agent", policy_type: "ppo" });
        if ("error" in agentResult) {
            console.error("❌ Failed to create agent:", agentResult.error);
            return;
        }
        console.log("✅ Agent created");

        // Run episode
        console.log(`\n🎮 Running episode (render: ${enableRendering})...`);
        
        let currentObs = obs;
        let totalReward = 0;
        let stepCount = 0;
        const maxSteps = enableRendering ? 50 : 100; // Shorter episode if rendering

        while (stepCount < maxSteps) {
            // Agent selects action
            const actionResult = await Agent.select_action({ 
                agent: "demo_agent", 
                obs: currentObs 
            });
            
            if ("error" in actionResult) {
                console.error("❌ Action selection failed:", actionResult.error);
                break;
            }

            // Step environment
            const stepResult = await Environment.step({ 
                episode, 
                action: actionResult.action 
            });
            
            if ("error" in stepResult) {
                console.error("❌ Environment step failed:", stepResult.error);
                break;
            }

            totalReward += stepResult.reward;
            stepCount += 1;
            currentObs = stepResult.obs;

            // Progress reporting
            if (enableRendering) {
                // Render every step when visual mode is on
                await Environment.render({ episode });
                if (stepCount % 5 === 0) {
                    console.log(`  Step ${stepCount}: reward = ${stepResult.reward.toFixed(3)}, total = ${totalReward.toFixed(3)}`);
                }
                // Small delay for better visual experience
                await new Promise(resolve => setTimeout(resolve, 100));
            } else {
                // Progress every 10 steps in fast mode
                if (stepCount % 10 === 0) {
                    console.log(`  Step ${stepCount}: reward = ${stepResult.reward.toFixed(3)}, total = ${totalReward.toFixed(3)}`);
                }
            }

            if (stepResult.done) {
                console.log("Episode terminated early");
                break;
            }
        }

        console.log(`\n📈 Episode completed!`);
        console.log(`  Mode: ${enableRendering ? "Visual" : "Fast"}`);
        console.log(`  Steps: ${stepCount}`);
        console.log(`  Total reward: ${totalReward.toFixed(3)}`);
        console.log(`  Average reward: ${(totalReward / stepCount).toFixed(3)}`);

        if (enableRendering) {
            console.log("\n📺 How was the visual experience?");
            console.log("   - Did the window appear and stay stable?");
            console.log("   - Was there any flickering?");
            console.log("   - Did the swimmer move smoothly?");
        }

    } catch (error) {
        console.error("❌ Demo failed:", error);
    }
}

if (import.meta.main) {
    await main();
}

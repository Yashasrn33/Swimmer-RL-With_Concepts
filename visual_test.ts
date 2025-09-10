// Simple visual test to check if rendering works without flickering
import {
    Logging,
    SyncConcept,
} from "./engine/mod.ts";

import { EnvironmentConcept } from "./concepts/Environment.ts";
import { AgentConcept } from "./concepts/Agent.ts";

async function visualTest() {
    console.log("🎬 Visual Rendering Test");
    console.log("This will test if the swimmer appears without flickering\n");

    const Sync = new SyncConcept();
    Sync.logging = Logging.OFF;

    const concepts = {
        Environment: new EnvironmentConcept(),
        Agent: new AgentConcept(),
    };

    const { Environment, Agent } = Sync.instrument(concepts);

    try {
        // Test 1: Create environment with rendering
        console.log("Test 1: Creating visual environment...");
        const envResult = await Environment.create({ 
            environment: "Swimmer-v5", 
            render_mode: "human"  // Enable visual display
        });
        
        if ("error" in envResult) {
            console.error("❌ Failed to create environment:", envResult.error);
            return;
        }
        
        const { episode, obs } = envResult;
        console.log("✅ Environment created with visual rendering");
        console.log("🎯 You should see a Swimmer-v5 window appear\n");

        // Create agent
        const agentResult = await Agent.create({ agent: "test_agent", policy_type: "ppo" });
        if ("error" in agentResult) {
            console.error("❌ Failed to create agent:", agentResult.error);
            return;
        }

        // Test 2: Take a few steps with steady rendering
        console.log("Test 2: Taking 10 steps with rendering...");
        console.log("The display should update smoothly without flickering\n");
        
        let currentObs = obs;
        
        for (let step = 1; step <= 10; step++) {
            console.log(`Step ${step}/10:`);
            
            // Agent selects action
            const actionResult = await Agent.select_action({ 
                agent: "test_agent", 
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

            console.log(`  Reward: ${stepResult.reward.toFixed(3)}`);
            
            // Render the current state
            const renderResult = await Environment.render({ episode });
            if ("error" in renderResult) {
                console.warn(`  ⚠️ Render warning: ${renderResult.error}`);
            } else {
                console.log(`  ✅ Rendered successfully`);
            }

            currentObs = stepResult.obs;
            
            // Pause to let you observe the display
            console.log("  (Pausing 1 second to observe display...)\n");
            await new Promise(resolve => setTimeout(resolve, 1000));
            
            if (stepResult.done) {
                console.log("Episode terminated early");
                break;
            }
        }

        console.log("🎬 Visual test completed!");
        console.log("📺 Did you see the swimmer moving smoothly in the window?");
        console.log("📺 Was there any flickering or window opening/closing?");

        // Clean up
        console.log("\n🧹 Cleaning up...");
        // The gym server should stay alive until the process ends

    } catch (error) {
        console.error("❌ Test failed:", error);
    }
}

if (import.meta.main) {
    await visualTest();
}

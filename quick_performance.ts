// Quick performance check script
import {
    Logging,
    SyncConcept,
} from "./engine/mod.ts";

import { EnvironmentConcept } from "./concepts/Environment.ts";
import { AgentConcept } from "./concepts/Agent.ts";

async function quickPerformanceTest() {
    console.log("⚡ **Quick Performance Test**\n");

    const Sync = new SyncConcept();
    Sync.logging = Logging.OFF;

    const concepts = {
        Environment: new EnvironmentConcept(),
        Agent: new AgentConcept(),
    };

    const { Environment, Agent } = Sync.instrument(concepts);

    try {
        // Create environment (no rendering for speed)
        console.log("🏊‍♂️ Setting up test environment...");
        const envResult = await Environment.create({ 
            environment: "Swimmer-v5", 
            render_mode: "rgb_array"  // Fast mode
        });
        
        if ("error" in envResult) {
            console.error("❌ Failed to create environment:", envResult.error);
            return;
        }
        
        const { episode, obs } = envResult;

        // Test different agent types
        const agents = [
            { name: "Random Agent", type: "random" },
            { name: "PPO Agent", type: "ppo" }
        ];

        for (const agentInfo of agents) {
            console.log(`\n🤖 Testing ${agentInfo.name}...`);
            
            // Create agent
            const agentResult = await Agent.create({ 
                agent: `test_${agentInfo.type}`, 
                policy_type: agentInfo.type 
            });
            
            if ("error" in agentResult) {
                console.error(`❌ Failed to create ${agentInfo.name}:`, agentResult.error);
                continue;
            }

            // Try to load model if PPO
            if (agentInfo.type === "ppo") {
                const loadResult = await Agent.load_model({
                    agent: `test_${agentInfo.type}`,
                    model_path: "./models/ppo_swimmer.json"
                });
                if ("error" in loadResult) {
                    console.log(`   📝 Using untrained PPO model (no saved model found)`);
                } else {
                    console.log(`   ✅ Loaded trained model`);
                }
            }

            // Reset environment
            await Environment.reset({ episode });
            
            // Run short test (50 steps)
            let currentObs = obs;
            let totalReward = 0;
            const testSteps = 50;
            const startTime = Date.now();

            for (let step = 0; step < testSteps; step++) {
                // Agent selects action
                const actionResult = await Agent.select_action({ 
                    agent: `test_${agentInfo.type}`, 
                    obs: currentObs 
                });
                
                if ("error" in actionResult) break;

                // Step environment
                const stepResult = await Environment.step({ 
                    episode, 
                    action: actionResult.action 
                });
                
                if ("error" in stepResult) break;

                totalReward += stepResult.reward;
                currentObs = stepResult.obs;
                
                if (stepResult.done) break;
            }

            const testTime = Date.now() - startTime;
            const avgReward = totalReward / testSteps;

            console.log(`   📊 Results (${testSteps} steps):`);
            console.log(`      Total reward: ${totalReward.toFixed(3)}`);
            console.log(`      Average reward per step: ${avgReward.toFixed(3)}`);
            console.log(`      Test time: ${testTime}ms`);
            console.log(`      Performance: ${avgReward > -0.5 ? '🏆 Good' : avgReward > -1.0 ? '👍 Decent' : '🔧 Needs improvement'}`);
        }

        // Performance comparison
        console.log(`\n📈 **Performance Comparison**`);
        console.log(`   • Random agents typically score around -1.0 to -2.0 per step`);
        console.log(`   • Good trained agents can achieve 0.0+ per step`);
        console.log(`   • The Swimmer-v5 reward is based on forward velocity minus control cost`);

        console.log(`\n💡 **Next Steps**`);
        console.log(`   • To improve performance: run more training episodes`);
        console.log(`   • To see detailed metrics: deno run --allow-read --allow-write analyze_performance.ts`);
        console.log(`   • To watch agent swim: deno run --allow-read --allow-write --allow-run main.ts`);
        console.log(`   • To train longer: deno run --allow-read --allow-write --allow-run train.ts`);

    } catch (error) {
        console.error("❌ Test failed:", error);
    }
}

if (import.meta.main) {
    await quickPerformanceTest();
}

// Performance analysis script
import { parse } from "https://deno.land/std@0.208.0/csv/mod.ts";

interface MetricData {
    episode: number;
    reward: number;
    loss: number;
    timestamp: number;
}

async function calculateMovingAverage(data: number[], window: number): Promise<number[]> {
    const result: number[] = [];
    for (let i = 0; i < data.length; i++) {
        const start = Math.max(0, i - window + 1);
        const values = data.slice(start, i + 1);
        const avg = values.reduce((sum, val) => sum + val, 0) / values.length;
        result.push(avg);
    }
    return result;
}

async function analyzePerformance() {
    console.log("📊 **Performance Analysis for Swimmer RL Agent**\n");

    try {
        // Read and parse CSV data
        const csvText = await Deno.readTextFile("./results/metrics.csv");
        const records = parse(csvText, { skipFirstRow: true });
        
        if (records.length === 0) {
            console.log("❌ No training data found. Run training first!");
            return;
        }

        // Parse data
        const metrics: MetricData[] = records.map((record: any) => ({
            episode: parseInt(record.episode),
            reward: parseFloat(record.reward),
            loss: parseFloat(record.loss),
            timestamp: parseInt(record.timestamp)
        }));

        console.log(`📈 **Training Summary**`);
        console.log(`   Total episodes: ${metrics.length}`);
        
        // Get unique episodes (remove duplicates from logging)
        const episodeMap = new Map<number, MetricData>();
        metrics.forEach(metric => {
            if (!episodeMap.has(metric.episode) || metric.timestamp > episodeMap.get(metric.episode)!.timestamp) {
                episodeMap.set(metric.episode, metric);
            }
        });
        
        const uniqueMetrics = Array.from(episodeMap.values()).sort((a, b) => a.episode - b.episode);
        const rewards = uniqueMetrics.map(m => m.reward);
        const losses = uniqueMetrics.map(m => m.loss);

        console.log(`   Unique episodes: ${uniqueMetrics.length}`);
        console.log(`   Episode range: ${Math.min(...uniqueMetrics.map(m => m.episode))} - ${Math.max(...uniqueMetrics.map(m => m.episode))}`);

        // Basic statistics
        const avgReward = rewards.reduce((sum, r) => sum + r, 0) / rewards.length;
        const maxReward = Math.max(...rewards);
        const minReward = Math.min(...rewards);
        const stdReward = Math.sqrt(rewards.reduce((sum, r) => sum + Math.pow(r - avgReward, 2), 0) / rewards.length);

        console.log(`\n🎯 **Reward Statistics**`);
        console.log(`   Average reward: ${avgReward.toFixed(3)}`);
        console.log(`   Best reward: ${maxReward.toFixed(3)}`);
        console.log(`   Worst reward: ${minReward.toFixed(3)}`);
        console.log(`   Standard deviation: ${stdReward.toFixed(3)}`);

        // Find best episode
        const bestEpisode = uniqueMetrics.find(m => m.reward === maxReward);
        if (bestEpisode) {
            console.log(`   Best episode: #${bestEpisode.episode} (reward: ${bestEpisode.reward.toFixed(3)})`);
        }

        // Moving averages
        const ma10 = await calculateMovingAverage(rewards, 10);
        const ma50 = await calculateMovingAverage(rewards, 50);
        const ma100 = await calculateMovingAverage(rewards, 100);

        console.log(`\n📊 **Moving Averages (most recent)**`);
        console.log(`   Last 10 episodes: ${ma10[ma10.length - 1]?.toFixed(3) || 'N/A'}`);
        console.log(`   Last 50 episodes: ${ma50[ma50.length - 1]?.toFixed(3) || 'N/A'}`);
        console.log(`   Last 100 episodes: ${ma100[ma100.length - 1]?.toFixed(3) || 'N/A'}`);

        // Learning progress analysis
        const firstQuarter = rewards.slice(0, Math.floor(rewards.length / 4));
        const lastQuarter = rewards.slice(-Math.floor(rewards.length / 4));
        
        const firstQuarterAvg = firstQuarter.reduce((sum, r) => sum + r, 0) / firstQuarter.length;
        const lastQuarterAvg = lastQuarter.reduce((sum, r) => sum + r, 0) / lastQuarter.length;
        const improvement = lastQuarterAvg - firstQuarterAvg;

        console.log(`\n🚀 **Learning Progress**`);
        console.log(`   First quarter average: ${firstQuarterAvg.toFixed(3)}`);
        console.log(`   Last quarter average: ${lastQuarterAvg.toFixed(3)}`);
        console.log(`   Improvement: ${improvement.toFixed(3)} (${improvement > 0 ? '✅ Positive' : '❌ Negative'})`);

        // Loss statistics (if available)
        const nonZeroLosses = losses.filter(l => l > 0);
        if (nonZeroLosses.length > 0) {
            const avgLoss = nonZeroLosses.reduce((sum, l) => sum + l, 0) / nonZeroLosses.length;
            console.log(`\n🔥 **Training Loss**`);
            console.log(`   Episodes with loss data: ${nonZeroLosses.length}`);
            console.log(`   Average loss: ${avgLoss.toFixed(6)}`);
            console.log(`   Latest loss: ${losses[losses.length - 1]?.toFixed(6) || 'N/A'}`);
        }

        // Performance categories
        const excellent = rewards.filter(r => r > avgReward + stdReward).length;
        const good = rewards.filter(r => r > avgReward && r <= avgReward + stdReward).length;
        const poor = rewards.filter(r => r <= avgReward - stdReward).length;
        const average = rewards.length - excellent - good - poor;

        console.log(`\n🏆 **Performance Distribution**`);
        console.log(`   Excellent (> μ + σ): ${excellent} episodes (${(excellent/rewards.length*100).toFixed(1)}%)`);
        console.log(`   Good (μ to μ + σ): ${good} episodes (${(good/rewards.length*100).toFixed(1)}%)`);
        console.log(`   Average (μ - σ to μ): ${average} episodes (${(average/rewards.length*100).toFixed(1)}%)`);
        console.log(`   Poor (< μ - σ): ${poor} episodes (${(poor/rewards.length*100).toFixed(1)}%)`);

        // Recent performance trend
        const recentEpisodes = Math.min(50, rewards.length);
        const recent = rewards.slice(-recentEpisodes);
        const recentTrend = recent.slice(-10).reduce((sum, r) => sum + r, 0) / 10 - 
                           recent.slice(0, 10).reduce((sum, r) => sum + r, 0) / 10;

        console.log(`\n📈 **Recent Trend (last ${recentEpisodes} episodes)**`);
        console.log(`   Trend direction: ${recentTrend > 0 ? '📈 Improving' : recentTrend < 0 ? '📉 Declining' : '➡️ Stable'}`);
        console.log(`   Trend magnitude: ${Math.abs(recentTrend).toFixed(3)}`);

        // Recommendations
        console.log(`\n💡 **Recommendations**`);
        if (improvement > 0) {
            console.log(`   ✅ Agent is learning! Consider continuing training.`);
        } else {
            console.log(`   ⚠️ Agent may need hyperparameter tuning.`);
        }
        
        if (stdReward > Math.abs(avgReward)) {
            console.log(`   ⚠️ High variance - consider adjusting learning rate.`);
        }

        if (avgReward < -10) {
            console.log(`   🎯 Performance is low - agent needs more training.`);
        } else if (avgReward > 0) {
            console.log(`   🏆 Good performance! Agent is swimming effectively.`);
        }

        // Save summary
        const summary = {
            total_episodes: uniqueMetrics.length,
            avg_reward: avgReward,
            best_reward: maxReward,
            worst_reward: minReward,
            improvement: improvement,
            recent_trend: recentTrend,
            performance_distribution: {
                excellent: excellent,
                good: good,
                average: average,
                poor: poor
            }
        };

        await Deno.writeTextFile("./results/performance_summary.json", JSON.stringify(summary, null, 2));
        console.log(`\n💾 Performance summary saved to: ./results/performance_summary.json`);

    } catch (error) {
        console.error("❌ Error analyzing performance:", error);
    }
}

if (import.meta.main) {
    await analyzePerformance();
}

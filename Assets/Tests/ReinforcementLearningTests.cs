using System.IO;
using System.Text;
using NUnit.Framework;
using Keiwando.JSON;

public class ReinforcementLearningTests {

    [TestCase(1f, true)]
    [TestCase(-1f, false)]
    public void PolicyGradientMovesThePolicyInTheAdvantageDirection(float advantage, bool shouldIncreaseOutput) {
        var network = new FeedForwardNetwork(
            inputCount: 1,
            outputCount: 1,
            settings: new NeuralNetworkSettings(new int[0]),
            weights: new float[] { 0f }
        );
        network.Inputs[0] = 1f;
        var sample = network.CapturePolicyGradientSample(new float[] { 0.8f });
        sample.Advantage = advantage;

        network.TrainPolicyGradient(
            new FeedForwardNetwork.PolicyGradientSample[] { sample },
            standardDeviation: 0.15f,
            learningRate: 0.01f
        );

        if (shouldIncreaseOutput) {
            Assert.Greater(network.CalculateOutputs()[0], 0.5f);
        } else {
            Assert.Less(network.CalculateOutputs()[0], 0.5f);
        }
    }

    [Test]
    public void ReinforcementLearningSettingSurvivesJsonRoundTrip() {
        var settings = SimulationSettings.Default;
        settings.ReinforcementLearningEnabled = true;

        var decoded = SimulationSettings.Decode(settings.Encode());

        Assert.IsTrue(decoded.ReinforcementLearningEnabled);
    }

    [Test]
    public void ReinforcementLearningSettingSurvivesBinaryRoundTrip() {
        var settings = SimulationSettings.Default;
        settings.ReinforcementLearningEnabled = true;

        using (var stream = new MemoryStream()) {
            using (var writer = new BinaryWriter(stream, Encoding.UTF8, true)) {
                settings.Encode(writer);
            }

            stream.Position = 0;
            using (var reader = new BinaryReader(stream)) {
                Assert.IsTrue(SimulationSettings.Decode(reader).ReinforcementLearningEnabled);
            }
        }
    }
}

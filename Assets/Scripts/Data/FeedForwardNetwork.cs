using System;
using System.Collections.Generic;
using System.Text;

public class FeedForwardNetwork: IChromosomeEncodable<string>, IChromosomeEncodable<float[]> {

    public class PolicyGradientSample {
        public float[] Inputs { get; private set; }
        public float[] Actions { get; private set; }
        public float[] Means { get; private set; }
        public float Advantage { get; set; }

        internal PolicyGradientSample(float[] inputs, float[] actions, float[] means) {
            Inputs = inputs;
            Actions = actions;
            Means = means;
        }
    }

    private struct Constants {
        public static float MIN_WEIGHT = -3.0f;
        public static float MAX_WEIGHT = 3.0f;
    }

    public int NumberOfLayers { get { return layerSizes.Length; } }
    public int NumberOfInputs { get { return layerSizes[0]; } }
    public int NumberOfOutputs { get { return layerSizes[layerSizes.Length - 1]; } }

    public float[] Inputs { get; set; }

    private int[] layerSizes;

    private float[][][] weights;

    // Optimization
    private float[][] tempResults;
    private StringBuilder builder;

    
    private FeedForwardNetwork(int inputCount, int outputCount, NeuralNetworkSettings settings) {

        // Setup layerSizes
        int layerCount = settings.NumberOfIntermediateLayers + 2;
        this.layerSizes = new int[layerCount];
        this.layerSizes[0] = inputCount;
        this.layerSizes[layerCount - 1] = outputCount;
        for (int i = 1; i < layerCount - 1; i++) {
            layerSizes[i] = settings.NodesPerIntermediateLayer[i - 1];
        }

        this.Inputs = new float[inputCount];
    }

    public FeedForwardNetwork(
        int inputCount, 
        int outputCount, 
        NeuralNetworkSettings settings, 
        float[] weights
    ) : this(inputCount, outputCount, settings) {

        // Create weights arrays
        if (weights == null || weights.Length == 0) {
            SetupRandomWeights();
        } else {
            this.weights = WeightsFromFloatArray(weights);
        }
        
        InitializeTempResults();
    }

    public FeedForwardNetwork(
        int inputCount, 
        int outputCount, 
        NeuralNetworkSettings settings, 
        string encoded = ""
    ) : this(inputCount, outputCount, settings) {

        // Create weights arrays
        if (string.IsNullOrEmpty(encoded)) {
            SetupRandomWeights();            
        } else {
            // Decode Weights
            this.weights = WeightsFromBinaryString(encoded);
        }

        InitializeTempResults();
    }

    private void InitializeTempResults() {
        this.tempResults = new float[weights.Length][];
        for (int i = 0; i < weights.Length; i++) {
            int cols = weights[i][0].Length;
            this.tempResults[i] = new float[cols];
        }
    }

    private void SetupRandomWeights() {
        this.weights = new float[layerSizes.Length - 1][][];
        for (int i = 0; i < weights.Length; i++) {
            this.weights[i] = MatrixUtils.CreateRandomMatrix2D(
                layerSizes[i], layerSizes[i + 1], 
                Constants.MIN_WEIGHT, Constants.MAX_WEIGHT
            );
        }
    }

    public static void PopulateRandomWeights(float[] weights) {
        for (int i = 0; i < weights.Length; i++) {
            weights[i] = UnityEngine.Random.Range(Constants.MIN_WEIGHT, Constants.MAX_WEIGHT);
        }
    }
    
    public float[] CalculateOutputs() {

        float[] result = Inputs;

        for (int i = 0; i < weights.Length; i++) {

            float[][] layerWeights = weights[i];
            float[] tempResultVec = tempResults[i];

            result = MatrixUtils.MatrixProductTranspose(layerWeights, result, tempResultVec);
            ApplySigmoid(result);
        }

        return result;
    }

    public static float[] SamplePolicyActions(float[] means, float standardDeviation) {
        if (standardDeviation <= 0f) {
            throw new ArgumentOutOfRangeException(nameof(standardDeviation));
        }

        var actions = new float[means.Length];
        for (int i = 0; i < means.Length; i++) {
            float firstRandom = Math.Max(UnityEngine.Random.value, 0.000001f);
            float secondRandom = UnityEngine.Random.value;
            float normalSample = (float)(Math.Sqrt(-2.0 * Math.Log(firstRandom))
                * Math.Cos(2.0 * Math.PI * secondRandom));
            actions[i] = Math.Max(0f, Math.Min(1f, means[i] + standardDeviation * normalSample));
        }
        return actions;
    }

    public PolicyGradientSample CapturePolicyGradientSample(float[] actions) {
        return CapturePolicyGradientSample(actions, CalculateOutputs());
    }

    public PolicyGradientSample CapturePolicyGradientSample(float[] actions, float[] means) {
        if (actions == null || means == null || actions.Length != NumberOfOutputs || means.Length != NumberOfOutputs) {
            throw new ArgumentException("Policy actions and means must match the network output count.");
        }

        return new PolicyGradientSample(
            (float[])Inputs.Clone(),
            (float[])actions.Clone(),
            (float[])means.Clone()
        );
    }

    public void TrainPolicyGradient(
        IList<PolicyGradientSample> samples,
        float standardDeviation,
        float learningRate
    ) {
        if (standardDeviation <= 0f) {
            throw new ArgumentOutOfRangeException(nameof(standardDeviation));
        }
        if (learningRate < 0f) {
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        }
        if (samples == null || samples.Count == 0 || learningRate == 0f) {
            return;
        }

        var weightGradients = new float[weights.Length][][];
        for (int layer = 0; layer < weights.Length; layer++) {
            weightGradients[layer] = new float[weights[layer].Length][];
            for (int input = 0; input < weights[layer].Length; input++) {
                weightGradients[layer][input] = new float[weights[layer][input].Length];
            }
        }

        int samplesWithAdvantage = 0;
        float variance = standardDeviation * standardDeviation;
        foreach (PolicyGradientSample sample in samples) {
            if (sample == null || sample.Advantage == 0f) {
                continue;
            }
            if (sample.Inputs.Length != NumberOfInputs
                || sample.Actions.Length != NumberOfOutputs
                || sample.Means.Length != NumberOfOutputs) {
                throw new ArgumentException("Policy-gradient samples must match this network's input and output counts.");
            }

            var activations = new float[weights.Length + 1][];
            activations[0] = sample.Inputs;
            for (int layer = 0; layer < weights.Length; layer++) {
                activations[layer + 1] = new float[layerSizes[layer + 1]];
                for (int output = 0; output < layerSizes[layer + 1]; output++) {
                    float sum = 0f;
                    for (int input = 0; input < layerSizes[layer]; input++) {
                        sum += weights[layer][input][output] * activations[layer][input];
                    }
                    activations[layer + 1][output] = Sigmoid(sum);
                }
            }

            var deltas = new float[weights.Length][];
            int outputLayer = weights.Length - 1;
            deltas[outputLayer] = new float[layerSizes[outputLayer + 1]];
            for (int output = 0; output < deltas[outputLayer].Length; output++) {
                float mean = sample.Means[output];
                float score = (sample.Actions[output] - mean) / variance;
                deltas[outputLayer][output] = sample.Advantage * score * mean * (1f - mean);
            }

            for (int layer = outputLayer - 1; layer >= 0; layer--) {
                deltas[layer] = new float[layerSizes[layer + 1]];
                for (int node = 0; node < deltas[layer].Length; node++) {
                    float propagatedDelta = 0f;
                    for (int nextNode = 0; nextNode < deltas[layer + 1].Length; nextNode++) {
                        propagatedDelta += deltas[layer + 1][nextNode] * weights[layer + 1][node][nextNode];
                    }
                    float activation = activations[layer + 1][node];
                    deltas[layer][node] = propagatedDelta * activation * (1f - activation);
                }
            }

            for (int layer = 0; layer < weights.Length; layer++) {
                for (int input = 0; input < weights[layer].Length; input++) {
                    for (int output = 0; output < weights[layer][input].Length; output++) {
                        weightGradients[layer][input][output] += deltas[layer][output] * activations[layer][input];
                    }
                }
            }
            samplesWithAdvantage++;
        }

        if (samplesWithAdvantage == 0) {
            return;
        }

        float gradientScale = learningRate / samplesWithAdvantage;
        for (int layer = 0; layer < weights.Length; layer++) {
            for (int input = 0; input < weights[layer].Length; input++) {
                for (int output = 0; output < weights[layer][input].Length; output++) {
                    weights[layer][input][output] = Math.Max(Constants.MIN_WEIGHT, Math.Min(
                        Constants.MAX_WEIGHT,
                        weights[layer][input][output] + gradientScale * weightGradients[layer][input][output]
                    ));
                }
            }
        }
    }

    public string ToBinaryString() {
        
        if (builder == null)
			builder = new StringBuilder();
		else
			builder.Length = 0;

		if (NumberOfOutputs == 0) return "";

		for (int i = 0; i < weights.Length; i++) {

			ConversionUtils.MatrixToString(weights[i], builder);
		}

		return builder.ToString();
    }

    public float[] ToFloatArray() {

        int weightCount = GetTotalWeightCount();
        float[] allWeights = new float[weightCount];
        int weightIndex = 0;

        for (int i = 0; i < NumberOfLayers - 1; i++) {
            int rows = layerSizes[i];
			int cols = layerSizes[i+1];
            for (int row = 0; row < rows; row++) {
                for (int col = 0; col < cols; col++) {
                    allWeights[weightIndex] = this.weights[i][row][col];       
                    weightIndex++;
                }
            }
        }
        return allWeights;
    }

    private int GetTotalWeightCount() {
        int totalWeightCount = 0;
        for (int i = 0; i < NumberOfLayers - 1; i++) {
            totalWeightCount += this.weights[i].Length * this.weights[i][0].Length;
        }
        return totalWeightCount;
    }

    public static float Sigmoid(float x) {
		return (float)(1 / (1 + Math.Exp(-x)));
	}

    public static void ApplySigmoid(float[] vector) {
        for (int i = 0; i < vector.Length; i++) {
            vector[i] = Sigmoid(vector[i]);
        }
    }

    private float[][][] WeightsFromBinaryString(string encoded) {

        float[][][] matrices = new float[NumberOfLayers - 1][][];
		int strIndex = 0;
		// split the cromosome into the required sizes and turn the substrings into weight matrices.
		for (int i = 0; i < NumberOfLayers - 1; i++) {
			int rows = layerSizes[i];
			int cols = layerSizes[i+1];
			int substrLength = rows * cols * 32;

			matrices[i] = ConversionUtils.BinaryStringToMatrix(rows, cols, encoded, strIndex); 
            // Non Optimized equivalent calls
            // string substr = chromosome.Substring(strIndex, substrLength);
			//matrices[i] = MatrixFromString(rows, cols, substr); 

			strIndex += substrLength;
		}

		return matrices;
    }

    private float[][][] WeightsFromFloatArray(float[] weights) {

        float[][][] matrices = new float[NumberOfLayers - 1][][];
        int weightIndex = 0;

        for (int i = 0; i < NumberOfLayers - 1; i++) {
            int rows = layerSizes[i];
            int cols = layerSizes[i + 1];
            int weightsInMatrix = rows * cols;

            var matrix = new float[rows][];
            for (int row = 0; row < rows; row++) {
                matrix[row] = new float[cols];
                for (int col = 0; col < cols; col++) {
                    matrix[row][col] = weights[weightIndex];
                    weightIndex++;
                }
            }
            matrices[i] = matrix;
        }
        return matrices;
    }

    string IChromosomeEncodable<string>.ToChromosome() {
        return ToBinaryString();
    }

    float[] IChromosomeEncodable<float[]>.ToChromosome() {
        return ToFloatArray();
    }
}
#include "../TestCLI.hpp"
#include "nn/RethrowVisitor.hpp"
#include "nn/attention/ScaledDotProductAttention.hpp"
#include "nn/attention/FlashAttentionOp.hpp"

#include "transformers/models/qwen2/Qwen2TokenizerFast.hpp"
#include "transformers/models/qwen3/Qwen3RMSNorm.hpp"
#include "transformers/models/qwen3/Qwen3Config.hpp"
#include "transformers/models/qwen3/Qwen3MLP.hpp"
#include "transformers/models/qwen3/Qwen3RotaryEmbedding.hpp"
#include "transformers/models/qwen3/Qwen3Attention.hpp"
#include "transformers/models/qwen3/Qwen3DecoderLayer.hpp"
#include "transformers/models/qwen3/Qwen3Model.hpp"
#include "transformers/models/qwen3/Qwen3ForCausalLM.hpp"

class TestQwen3CLI : public TestCLI {
public:
    TestQwen3CLI(int argc, char** argv) : TestCLI(argc, argv) {}

    virtual Computation<std::vector<Tensor>> compute(Context& context) {
        if (args_.get(0) == "Qwen3RMSNorm") {
            Computation<void> computation({&context});

            auto hidden_size = args_.get_one<int64_t>("--hidden_size");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            Qwen3RMSNorm model(hidden_size);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3MLP") {
            Computation<void> computation({&context});

            Qwen3Config config;
            config.hidden_size = args_.get_optional<int64_t>("--hidden_size").value_or(config.hidden_size);
            config.intermediate_size = args_.get_optional<int64_t>("--intermediate_size").value_or(config.intermediate_size);

            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});

            Qwen3MLP model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *hidden_states);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3RotaryEmbedding") {
            Computation<void> computation({&context});

            Qwen3Config config;
            config.head_dim = args_.get_optional<int64_t>("--head_dim").value_or(config.head_dim);
            config.rope_theta = args_.get_optional<int64_t>("--rope_theta").value_or(config.rope_theta);

            auto x = args_.get_one<Computation<Tensor>>("--x", {computation});
            auto position_ids = args_.get_one<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});

            Qwen3RotaryEmbedding model(config);

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, *x, *position_ids);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3Attention") {
            Computation<void> computation({&context});

            Qwen3Config config;
            config.head_dim = args_.get_optional<int64_t>("--head_dim").value_or(config.head_dim);
            config.hidden_size = args_.get_optional<int64_t>("--hidden_size").value_or(config.hidden_size);
            config.num_attention_heads = args_.get_optional<int64_t>("--num_attention_heads").value_or(config.num_attention_heads);
            config.num_key_value_heads = args_.get_optional<int64_t>("--num_key_value_heads").value_or(config.num_key_value_heads);

            auto position_ids = args_.get_one<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});
            auto attention_mask = args_.get_optional<Computation<Tensor>>("--attention_mask", {computation});
            auto past_key_values = args_.get_optional<Computation<Tensor>>("--past_key_values", {computation});
            auto layer_idx = args_.get_one<int>("--layer_idx");

            Qwen3Attention<ScaledDotProductAttention<FlashAttentionOp>> model(config, layer_idx);
            Qwen3RotaryEmbedding rotary_emb(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, rotary_emb, *hidden_states, *position_ids, attention_mask ? std::make_optional(**attention_mask) : std::nullopt, past_key_values ? std::make_optional(**past_key_values) : std::nullopt);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3DecoderLayer") {
            Computation<void> computation({&context});

            Qwen3Config config;
            config.hidden_size = args_.get_optional<int64_t>("--hidden_size").value_or(config.hidden_size);
            config.intermediate_size = args_.get_optional<int64_t>("--intermediate_size").value_or(config.intermediate_size);
            config.num_attention_heads = args_.get_optional<int64_t>("--num_attention_heads").value_or(config.num_attention_heads);
            config.num_key_value_heads = args_.get_optional<int64_t>("--num_key_value_heads").value_or(config.num_key_value_heads);
            config.max_position_embeddings = args_.get_optional<int64_t>("--num_key_value_heads").value_or(config.max_position_embeddings);

            auto layer_idx = args_.get_one<int>("--layer_idx");
            auto hidden_states = args_.get_one<Computation<Tensor>>("--hidden_states", {computation});
            auto position_ids = args_.get_one<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});

            Qwen3DecoderLayer model(config, layer_idx);
            Qwen3RotaryEmbedding rotary_emb(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                return model.forward(scope, rotary_emb, *hidden_states, *position_ids);
            });

            return Computation<Tensor>::all(result);
        }

        if (args_.get(0) == "Qwen3Model") {
            Computation<void> computation({&context});

            Qwen3Config config;
            config.vocab_size = args_.get_optional<int64_t>("--vocab_size").value_or(config.vocab_size);
            config.hidden_size = args_.get_optional<int64_t>("--hidden_size").value_or(config.hidden_size);
            config.intermediate_size = args_.get_optional<int64_t>("--intermediate_size").value_or(config.intermediate_size);
            config.num_hidden_layers = args_.get_optional<int64_t>("--num_hidden_layers").value_or(config.num_hidden_layers);
            config.num_attention_heads = args_.get_optional<int64_t>("--num_attention_heads").value_or(config.num_attention_heads);
            config.num_key_value_heads = args_.get_optional<int64_t>("--num_key_value_heads").value_or(config.num_key_value_heads);
            config.attention_bias = args_.get_optional<int64_t>("--attention_bias").value_or(config.attention_bias);
            config.rope_theta = args_.get_optional<int64_t>("--rope_theta").value_or(config.rope_theta);
            config.max_position_embeddings = args_.get_optional<int64_t>("--max_position_embeddings").value_or(config.max_position_embeddings);
            config.pad_token_id = args_.get_optional<int64_t>("--pad_token_id");
            config.head_dim = args_.get_optional<int64_t>("--head_dim").value_or(config.head_dim);

            auto input_ids = args_.get_optional<Computation<Tensor>>("--input_ids", {computation, Tensor::DType<int32_t>::value});
            auto input_embeds = args_.get_optional<Computation<Tensor>>("--input_embeds", {computation});
            auto attention_mask = args_.get_optional<Computation<Tensor>>("--attention_mask", {computation});
            auto position_ids = args_.get_optional<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});
            auto past_key_values = args_.get_optional<Computation<Tensor>>("--past_key_values", {computation});
            auto use_cache = args_.get_optional<bool>("--past_key_values ? std::make_optional(**past_key_values) : std::nullopt");
            auto extract_layer_hidden_states = args_.get_many<size_t>("--extract_layer_hidden_state");

            Qwen3Model model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> std::vector<Tensor> {
                std::map<size_t, Tensor> extract_hidden_states;

                for (auto& idx : extract_layer_hidden_states)
                    extract_hidden_states[idx] = Tensor();

                auto output = model.forward(
                    scope,
                    input_ids ? std::make_optional(**input_ids) : std::nullopt,
                    input_embeds ? std::make_optional(**input_embeds) : std::nullopt,
                    attention_mask ? std::make_optional(**attention_mask) : std::nullopt,
                    position_ids ? std::make_optional(**position_ids) : std::nullopt,
                    past_key_values ? std::make_optional(**past_key_values) : std::nullopt,
                    use_cache,
                    extract_layer_hidden_states.empty() ? nullptr : &extract_hidden_states);

                if (!extract_layer_hidden_states.empty()) {
                    std::vector<Tensor> hidden_states;

                    for (auto& [_, tensor] : extract_hidden_states)
                        hidden_states.push_back(tensor);

                    return hidden_states;
                }

                return {output};
            });

            return result;
        }

        if (args_.get(0) == "Qwen3ForCausalLM") {
            Computation<void> computation({&context});

            Qwen3Config config;
            config.vocab_size = args_.get_optional<int64_t>("--vocab_size").value_or(config.vocab_size);
            config.hidden_size = args_.get_optional<int64_t>("--hidden_size").value_or(config.hidden_size);
            config.intermediate_size = args_.get_optional<int64_t>("--intermediate_size").value_or(config.intermediate_size);
            config.num_hidden_layers = args_.get_optional<int64_t>("--num_hidden_layers").value_or(config.num_hidden_layers);
            config.num_attention_heads = args_.get_optional<int64_t>("--num_attention_heads").value_or(config.num_attention_heads);
            config.num_key_value_heads = args_.get_optional<int64_t>("--num_key_value_heads").value_or(config.num_key_value_heads);
            config.max_position_embeddings = args_.get_optional<int64_t>("--max_position_embeddings").value_or(config.max_position_embeddings);

            auto input_ids = args_.get_optional<Computation<Tensor>>("--input_ids", {computation, Tensor::DType<int32_t>::value});
            auto attention_mask = args_.get_optional<Computation<Tensor>>("--attention_mask", {computation});
            auto position_ids = args_.get_optional<Computation<Tensor>>("--position_ids", {computation, Tensor::DType<int32_t>::value});
            auto past_key_values = args_.get_optional<Computation<Tensor>>("--past_key_values", {computation});
            auto inputs_embeds = args_.get_optional<Computation<Tensor>>("--inputs_embeds", {computation});
            auto labels = args_.get_optional<Computation<Tensor>>("--labels", {computation});
            auto use_cache = args_.get_optional<bool>("--use_cache");
            auto logits_to_keep = args_.get_optional<int>("--logits_to_keep").value_or(0);
            
            Qwen3ForCausalLM model(config);

            CreateParametersVisitor create_parameters(context, args_);
            RethrowVisitor visitor(create_parameters);
            model.accept(visitor);
            visitor.rethrow();

            auto result = computation.scope([&](Scope scope) -> Tensor {
                // No hidden-state extraction: the logits are the output.
                return model.forward(
                    scope,
                    input_ids ? std::make_optional(**input_ids) : std::nullopt,
                    attention_mask ? std::make_optional(**attention_mask) : std::nullopt,
                    position_ids ? std::make_optional(**position_ids) : std::nullopt,
                    past_key_values ? std::make_optional(**past_key_values) : std::nullopt,
                    inputs_embeds ? std::make_optional(**inputs_embeds) : std::nullopt,
                    labels ? std::make_optional(**labels) : std::nullopt,
                    use_cache,
                    logits_to_keep
                ).value();
            });

            return Computation<Tensor>::all(result);
        }

        throw std::runtime_error("Uknown command: " + args_.get(0));
    }
};

int main(int argc, char** argv) {
    TestQwen3CLI cli(argc, argv);

    if (cli.args().get(0).rfind("Qwen2TokenizerFast", 0) == 0) {
        auto tokenizer_dir = cli.args().get_one<std::string>("--tokenizer_dir");

        auto tokenizer = Qwen2TokenizerFast::from_pretrained(tokenizer_dir);

        if (cli.args().get(0) == "Qwen2TokenizerFast_Encode") {
            auto text = cli.args().get_one<std::string>("--text");
            auto max_length = cli.args().get_optional<int>("--max_length").value_or(0);
            auto return_attention_mask = cli.args().get_optional<bool>("--return_attention_mask").value_or(false);
            
            std::vector<int> mask;

            auto tokens = tokenizer.encode(text, max_length, return_attention_mask ? &mask : nullptr);

            cli.print_tensor_like(tokens, Tensor::Shape{(int64_t)tokens.size()});

            if (return_attention_mask)
                cli.print_tensor_like(mask, Tensor::Shape{(int64_t)mask.size()});

            return EXIT_SUCCESS;
        }

        if (cli.args().get(0) == "Qwen2TokenizerFast_Decode") {
            auto ids = cli.args().get_many<int>("--ids");

            auto text = tokenizer.decode(ids);

            cli.print_tensor_like<std::string>({text}, Tensor::Shape{1});
            return EXIT_SUCCESS;
        }

        if (cli.args().get(0) == "Qwen2TokenizerFast_ApplyChatTemplate") {
            auto add_generation_prompt = cli.args().get_optional<bool>("--add_generation_prompt").value_or(true);
            auto enable_thinking = cli.args().get_optional<bool>("--enable_thinking").value_or(false);
            auto json_messages = cli.args().get_many<nlohmann::json>("--messages");

            std::vector<Qwen2TokenizerFast::Message> messages;
            messages.reserve(json_messages.size());

            for (auto& json : json_messages)
                messages.push_back({json["role"], json["content"]});

            auto text = tokenizer.apply_chat_template(messages, add_generation_prompt, enable_thinking);

            cli.print_tensor_like<std::string>({text}, Tensor::Shape{1});
            return EXIT_SUCCESS;
        }
    }

    return cli.main();
}

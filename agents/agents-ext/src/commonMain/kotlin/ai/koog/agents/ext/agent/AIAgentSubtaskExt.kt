package ai.koog.agents.ext.agent

import ai.koog.agents.core.agent.ToolCalls
import ai.koog.agents.core.agent.context.AIAgentFunctionalContext
import ai.koog.agents.core.agent.context.DetachedPromptExecutorAPI
import ai.koog.agents.core.annotation.InternalAgentsApi
import ai.koog.agents.core.dsl.extension.containsToolCalls
import ai.koog.agents.core.dsl.extension.extractToolCalls
import ai.koog.agents.core.dsl.extension.requestLLM
import ai.koog.agents.core.dsl.extension.requestLLMMultiple
import ai.koog.agents.core.dsl.extension.sendMultipleToolResults
import ai.koog.agents.core.dsl.extension.sendToolResult
import ai.koog.agents.core.dsl.extension.setToolChoiceRequired
import ai.koog.agents.core.environment.ReceivedToolResult
import ai.koog.agents.core.environment.executeTool
import ai.koog.agents.core.environment.toSafeResult
import ai.koog.agents.core.tools.Tool
import ai.koog.agents.core.tools.ToolDescriptor
import ai.koog.agents.core.tools.annotations.InternalAgentToolsApi
import ai.koog.prompt.llm.LLModel
import ai.koog.prompt.markdown.markdown
import ai.koog.prompt.message.Message
import ai.koog.prompt.params.LLMParams

/**
 * Executes a subtask with validation and verification of the results.
 * The method defines a subtask for the AI agent using the provided input
 * and additional parameters and ensures that the output is evaluated
 * based on its correctness and feedback.
 *
 * @param Input The type of the input provided to the subtask.
 * @param input The input data for the subtask, which will be used to
 * create and execute the task.
 * @param tools An optional list of tools that can be utilized during
 * the execution of the subtask.
 * @param llmModel An optional parameter specifying the LLM model to be used for the subtask.
 * @param llmParams Optional configuration parameters for the LLM, such as temperature
 * and token limits.
 * @param runMode The mode in which tools should be executed, either sequentially or in parallel.
 * @param assistantResponseRepeatMax An optional parameter specifying the maximum number of
 * retries for obtaining valid responses from the assistant.
 * @param defineTask A suspend function that defines the subtask as a string
 * based on the provided input.
 * @return A [CriticResult] object containing the verification status, feedback,
 * and the original input for the subtask.
 */
@OptIn(InternalAgentToolsApi::class, InternalAgentsApi::class)
public suspend inline fun <reified Input> AIAgentFunctionalContext.subtaskWithVerification(
    input: Input,
    tools: List<Tool<*, *>>? = null,
    llmModel: LLModel? = null,
    llmParams: LLMParams? = null,
    runMode: ToolCalls = ToolCalls.SEQUENTIAL,
    assistantResponseRepeatMax: Int? = null,
    defineTask: suspend AIAgentFunctionalContext.(input: Input) -> String
): CriticResult<Input> {
    val result = subtask<Input, CriticResultFromLLM>(
        input,
        tools,
        llmModel,
        llmParams,
        runMode,
        assistantResponseRepeatMax,
        defineTask
    )

    return CriticResult(
        successful = result.isCorrect,
        feedback = result.feedback,
        input = input
    )
}

/**
 * Executes a subtask within the larger context of an AI agent's functional operation. This method allows you to define a specific
 * task to be performed, utilizing the given input, tools, and optional configuration parameters.
 *
 * @param Input The type of input provided to the subtask.
 * @param Output The type of the output expected from the subtask.
 * @param input The input data required for the subtask execution.
 * @param tools A list of tools available for use within the subtask.
 * @param llmModel The optional large language model to be used during the subtask, if different from the default one.
 * @param llmParams The configuration parameters for the large language model, such as temperature, etc.
 * @param runMode The mode in which tools should be executed, either sequentially or in parallel.
 * @param assistantResponseRepeatMax The maximum number of times the assistant response can repeat. Useful to control redundant outputs.
 * @param defineTask A suspendable lambda defining the actual task logic, which takes the provided input and produces a task description.
 * @return The result of the subtask execution, as an instance of type Output.
 */
@OptIn(InternalAgentToolsApi::class)
public suspend inline fun <reified Input, reified Output> AIAgentFunctionalContext.subtask(
    input: Input,
    tools: List<Tool<*, *>>? = null,
    llmModel: LLModel? = null,
    llmParams: LLMParams? = null,
    runMode: ToolCalls = ToolCalls.SEQUENTIAL,
    assistantResponseRepeatMax: Int? = null,
    defineTask: suspend AIAgentFunctionalContext.(input: Input) -> String
): Output {
    val finishTool = identityTool<Output>()

    return subtask(input, tools, finishTool, llmModel, llmParams, runMode, assistantResponseRepeatMax, defineTask)
}

/**
 * Executes a subtask within the AI agent's functional context. This method enables the use of tools to
 * accomplish a specific task based on the input provided. It defines the task using an inline function,
 * employs tools iteratively, and attempts to complete the subtask with a designated finishing tool.
 *
 * @param input The input data required to define and execute the subtask.
 * @param tools An optional list of tools that can be utilized to accomplish the task, excluding the finishing tool.
 * @param finishTool A mandatory tool that determines the final result of the subtask by producing and transforming output.
 * @param llmModel An optional specific language learning model (LLM) to use for executing the subtask.
 * @param llmParams Optional parameters for configuring the behavior of the LLM during subtask execution.
 * @param runMode The mode in which tools should be executed, either sequentially or in parallel.
 * @param assistantResponseRepeatMax The maximum number of feedback attempts allowed from the language model if the subtask is not completed.
 * @param defineTask A suspendable function used to define the task based on the provided input.
 * @return The transformed final result of executing the finishing tool to complete the subtask.
 */
@OptIn(InternalAgentToolsApi::class, DetachedPromptExecutorAPI::class, InternalAgentsApi::class)
public suspend inline fun <reified Input, reified Output, reified OutputTransformed> AIAgentFunctionalContext.subtask(
    input: Input,
    tools: List<Tool<*, *>>? = null,
    finishTool: Tool<Output, OutputTransformed>,
    llmModel: LLModel? = null,
    llmParams: LLMParams? = null,
    runMode: ToolCalls = ToolCalls.SEQUENTIAL,
    assistantResponseRepeatMax: Int? = null,
    defineTask: suspend AIAgentFunctionalContext.(input: Input) -> String
): OutputTransformed {
    var fedbacksCount = 0
    val maxAssistantResponses = assistantResponseRepeatMax ?: SubgraphWithTaskUtils.ASSISTANT_RESPONSE_REPEAT_MAX

    val toolsSubset = tools?.map { it.descriptor } ?: llm.readSession { this.tools.toList() }

    val originalTools = llm.readSession { this.tools.toList() }

    // setup:
    llm.writeSession {
        if (finishTool.descriptor !in toolsSubset) {
            this.tools = toolsSubset + finishTool.descriptor
        }

        setToolChoiceRequired()
    }

    val task = defineTask(input)

    return when (runMode) {
        ToolCalls.SINGLE_RUN_SEQUENTIAL -> subtaskWithSingleToolMode(
            task,
            finishTool,
            runMode,
            originalTools,
            fedbacksCount,
            maxAssistantResponses
        )

        else -> subtaskWithMultiToolMode(
            task,
            finishTool,
            runMode,
            originalTools,
            fedbacksCount,
            maxAssistantResponses
        )
    }
}

/**
 * Executes a subtask by leveraging parallel tool execution and a finish tool for task completion.
 * This method processes the given task string and utilizes a set of tools to achieve intermediate results,
 * eventually invoking the specified finish tool to retrieve the final transformed output.
 *
 * @param task The string representing the subtask to be performed.
 * @param finishTool A tool object that signifies the end of the task when called, and provides the transformed output.
 * @param runMode Specifies the tool execution mode, e.g., parallel or sequential.
 * @param originalTools The original list of tool descriptors available at the start of the execution.
 * @param fedbacksCount The initial count of feedback attempts before the finish tool is successfully called.
 * @param maxAssistantResponses The maximum number of attempts the assistant can make before the process errors out.
 * @return The transformed output obtained from the finish tool execution.
 */
@InternalAgentsApi
@OptIn(DetachedPromptExecutorAPI::class, InternalAgentsApi::class)
public suspend inline fun <reified Output, reified OutputTransformed> AIAgentFunctionalContext.subtaskWithMultiToolMode(
    task: String,
    finishTool: Tool<Output, OutputTransformed>,
    runMode: ToolCalls,
    originalTools: List<ToolDescriptor>,
    fedbacksCount: Int,
    maxAssistantResponses: Int
): OutputTransformed {
    var fedbacksCount1 = fedbacksCount
    var responses = requestLLMMultiple(task)
    while (true) {
        when {
            responses.containsToolCalls() -> {
                val toolCalls = extractToolCalls(responses)
                val toolResults =
                    executeMultipleToolsHacked(toolCalls, finishTool, parallelTools = runMode == ToolCalls.PARALLEL)
                responses = sendMultipleToolResults(toolResults)

                toolResults.firstOrNull { it.tool == finishTool.descriptor.name }
                    ?.let { finishResult ->
                        // Restore original tools
                        llm.writeSession {
                            this.tools = originalTools
                        }

                        return finishResult.toSafeResult<OutputTransformed>().asSuccessful().result
                    }
            }

            else -> {
                if (fedbacksCount1++ > maxAssistantResponses) {
                    error(
                        "Unable to finish subtask. Reason: the model '${llm.model.id}' does not support tool choice, " +
                                "and was not able to call `${finishTool.name}` tool after " +
                                "<$maxAssistantResponses> attempts."
                    )
                }

                responses = requestLLMMultiple(
                    message = markdown {
                        h1("DO NOT CHAT WITH ME DIRECTLY! CALL TOOLS, INSTEAD.")
                        h2("IF YOU HAVE FINISHED, CALL `${finishTool.name}` TOOL!")
                    }
                )
            }
        }
    }
}

/**
 * Executes a subtask within the provided agent functional context using sequential tools until the specified finish tool
 * is called. This process ensures the task progresses through a series of tools and captures the output of the finish tool.
 *
 * The method interacts with the large language model (LLM) and a predefined set of tools to repeatedly attempt task
 * execution. If the task cannot reach a successful conclusion within the allowed number of assistant responses, it will
 * throw an error indicating the task could not be completed.
 *
 * @param task The subtask to be executed as a string description. It provides the context for LLM requests.
 * @param finishTool The designated tool indicating the completion of the subtask. Once this tool is called,
 * the method terminates successfully and returns its transformed output.
 * @param runMode Specifies the tool execution mode (e.g., sequential tool calls).
 * @param originalTools The list of available tools as tool descriptors that the agent can utilize during task execution.
 * @param fedbacksCount The initial count of feedback interactions. It serves as a counter for the number of assistant responses.
 * @param maxAssistantResponses The maximum number of assistant responses allowed before terminating the subtask execution.
 *
 * @return The transformed output of the finish tool after successful execution of the subtask.
 */
@InternalAgentsApi
@OptIn(DetachedPromptExecutorAPI::class, InternalAgentsApi::class)
public suspend inline fun <reified Output, reified OutputTransformed> AIAgentFunctionalContext.subtaskWithSingleToolMode(
    task: String,
    finishTool: Tool<Output, OutputTransformed>,
    runMode: ToolCalls,
    originalTools: List<ToolDescriptor>,
    fedbacksCount: Int,
    maxAssistantResponses: Int
): OutputTransformed {
    var fedbacksCount1 = fedbacksCount
    var response = requestLLM(task)
    while (true) {
        when {
            response is Message.Tool.Call -> {
                val toolResult = executeToolHacked(response, finishTool)
                response = sendToolResult(toolResult)

                if (toolResult.tool == finishTool.descriptor.name) {
                    llm.writeSession {
                        this.tools = originalTools
                    }

                    return toolResult.toSafeResult<OutputTransformed>().asSuccessful().result
                }
            }

            else -> {
                if (fedbacksCount1++ > maxAssistantResponses) {
                    error(
                        "Unable to finish subtask. Reason: the model '${llm.model.id}' does not support tool choice, " +
                                "and was not able to call `${finishTool.name}` tool after " +
                                "<$maxAssistantResponses> attempts."
                    )
                }

                response = requestLLM(
                    message = markdown {
                        h1("DO NOT CHAT WITH ME DIRECTLY! CALL TOOLS, INSTEAD.")
                        h2("IF YOU HAVE FINISHED, CALL `${finishTool.name}` TOOL!")
                    }
                )
            }
        }
    }
}

/**
 * Internal method. Not for public use.
 *
 * @param Output The type of the output produced by the finish tool.
 * @param OutputTransformed The type of the transformed output produced by the finish tool.
 * @param toolCalls A list of tool invocation requests, each containing the necessary details to execute a tool.
 * @param finishTool A specific tool to be treated as a finish tool, processed individually from other tools.
 * @param parallelTools A flag indicating whether other tools (non-finish tools) should be executed in parallel.
 * Defaults to `false`, meaning sequential execution.
 * @return A list of results from executing the tools. The results from the finish tool will appear first,
 * followed by results from other tools.
 */
@OptIn(InternalAgentToolsApi::class)
@InternalAgentsApi
public suspend inline fun <reified Output, reified OutputTransformed> AIAgentFunctionalContext.executeMultipleToolsHacked(
    toolCalls: List<Message.Tool.Call>,
    finishTool: Tool<Output, OutputTransformed>,
    parallelTools: Boolean = false
): List<ReceivedToolResult> {
    val finishTools = toolCalls.filter { it.tool == finishTool.descriptor.name }
    val normalTools = toolCalls.filterNot { it.tool == finishTool.descriptor.name }

    val finishToolResults = finishTools.map { toolCall ->
        executeFinishTool(toolCall, finishTool)
    }

    val normalToolResults = if (parallelTools) {
        environment.executeTools(normalTools)
    } else {
        normalTools.map { environment.executeTool(it) }
    }

    return finishToolResults + normalToolResults
}

/**
 * Executes a tool call with the provided tool and returns the resulting tool execution result.
 * This method is part of the internal agent functionality and processes a single*/
@OptIn(InternalAgentToolsApi::class)
@InternalAgentsApi
public suspend inline fun <reified Output, reified OutputTransformed> AIAgentFunctionalContext.executeToolHacked(
    toolCall: Message.Tool.Call,
    finishTool: Tool<Output, OutputTransformed>
): ReceivedToolResult = executeMultipleToolsHacked(listOf(toolCall), finishTool).first()

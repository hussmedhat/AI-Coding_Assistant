# orchestrator.py

from core.models import Intent, ConversationTurn
from classification.classifier import IntentClassifier
from explanation.explainer import CodeExplainer
from generation.generator import CodeGenerator
from rag.retriever import Retriever
from rag.relevance_checker import RelevanceChecker
from rag.knowledge_writer import KnowledgeWriter
from execution.code_runner import CodeRunner
from memory.conversation_memory import ConversationMemory


class Orchestrator:
    def __init__(
        self,
        classifier: IntentClassifier,
        explainer: CodeExplainer,
        generator: CodeGenerator,
        retriever: Retriever,
        relevance_checker: RelevanceChecker,
        knowledge_writer: KnowledgeWriter,
        code_runner: CodeRunner,
        memory: ConversationMemory
    ):
        self.classifier = classifier
        self.explainer = explainer
        self.generator = generator
        self.retriever = retriever
        self.relevance_checker = relevance_checker
        self.knowledge_writer = knowledge_writer
        self.code_runner = code_runner
        self.memory = memory

        self.pending_feedback_query = None

    def process_query(self, user_query: str, code: str = "") -> dict:
        # 1. Human Feedback Loop check
        if self.pending_feedback_query:
            success = self.knowledge_writer.learn_from_feedback(
                user_solution=user_query,
                original_query=self.pending_feedback_query
            )
            self.pending_feedback_query = None
            msg = (
                "Thank you! I have stored this solution in my knowledge base for future use."
                if success else "Something went wrong while saving that solution."
            )
            self._save_to_memory(user_query, msg)
            return {"type": "feedback_ack", "text": msg}

        # 2. Intent Classification
        classification = self.classifier.classify(user_query)
        intent = classification.intent
        memory_context = self.memory.get_context_string()

        # 3. Route 1: Explain Code (Strictly No RAG)
        if intent == Intent.EXPLAIN_CODE:
            explanation = self.explainer.explain(
                query=user_query, code=code, memory_context=memory_context
            )
            self._save_to_memory(user_query, explanation, intent)
            return {"type": "explanation", "text": explanation}

        # 4. Route 2: Generate Code
        retrieved_docs = self.retriever.retrieve(user_query)
        relevance = self.relevance_checker.check(user_query, retrieved_docs)

        if not relevance.is_relevant:
            self.pending_feedback_query = user_query
            fallback_msg = (
                "I couldn't find relevant knowledge for your request. "
                "Could you provide the correct solution so I can learn it for future interactions?"
            )
            self._save_to_memory(user_query, fallback_msg, intent)
            return {"type": "needs_feedback", "text": fallback_msg}

        generated = self.generator.generate(
            query=user_query,
            relevant_context=relevance.relevant_context,
            memory_context=memory_context
        )

        # If the model didn't return a parseable code block, don't try to run
        # or display empty code — surface the failure and stop here.
        if not generated.code:
            self._save_to_memory(user_query, generated.explanation, intent)
            return {"type": "generation_failed", "text": generated.explanation}

        execution_result = self.code_runner.run(generated.code, language=generated.language)

        assistant_response = f"{generated.explanation}\n\n```{generated.language}\n{generated.code}\n```"
        self._save_to_memory(user_query, assistant_response, intent)

        sources = [
            doc.metadata.get("task_id") or doc.metadata.get("source", "unknown")
            for doc in retrieved_docs
        ]

        return {
            "type": "generation",
            "explanation": generated.explanation,
            "code": generated.code,
            "language": generated.language,
            "sources": sources,
            "execution": execution_result,
        }

    def _save_to_memory(self, user_msg: str, assistant_msg: str, intent: Intent = None):
        turn = ConversationTurn(
            user_message=user_msg,
            assistant_response=assistant_msg,
            intent=intent
        )
        self.memory.add_turn(turn)
import re
import base64
import gradio as gr
from pathlib import Path
import time
import shutil
from typing import AsyncGenerator, List, Optional, Tuple
from gradio import ChatMessage

# MediBridge integration — every text message is wrapped with the patient-friendly
# preamble before reaching the agent, the final response is translated to the
# user's chosen language, and every (query, response, language) triple is
# logged to the audit DB. Telegram delivery fires only if both env vars are set.
from medibridge import (
    SUPPORTED_LANGUAGES,
    generate_voice_response,
    log_query,
    make_patient_friendly,
    send_telegram,
    translate,
)
# MediBridge voice layer: Whisper speech-to-text. text-to-speech is wrapped by
# medibridge.generate_voice_response above. Both are only exercised when the
# "Enable Voice Mode" toggle is on, so text-only behavior is untouched.
from voice_handler import transcribe_audio
from xray_validator import is_likely_xray
from confidence_display import get_disease_probabilities, format_as_html
from pdf_report_generator import generate_pdf_report


class ChatInterface:
    """
    A chat interface for interacting with a medical AI agent through Gradio.

    Handles file uploads, message processing, and chat history management.
    Supports both regular image files and DICOM medical imaging files.
    """

    def __init__(self, agent, tools_dict):
        """
        Initialize the chat interface.

        Args:
            agent: The medical AI agent to handle requests
            tools_dict (dict): Dictionary of available tools for image processing
        """
        self.agent = agent
        self.tools_dict = tools_dict
        self.upload_dir = Path("temp")
        self.upload_dir.mkdir(exist_ok=True)
        self.current_thread_id = None
        # Separate storage for original and display paths
        self.original_file_path = None  # For LLM (.dcm or other)
        self.display_file_path = None  # For UI (always viewable format)
        # MediBridge: state for confidence display + PDF report generation
        self.last_disease_probs = []
        self.last_explanation = ""
        self.last_language = "English"
        # MediBridge voice: last final response text, stored unconditionally
        # (even when no image is present) so TTS can speak it after the stream.
        self.last_response_text = ""

    def handle_upload(self, file_path: str) -> str:
        """
        Handle new file upload and set appropriate paths.

        Args:
            file_path (str): Path to the uploaded file

        Returns:
            str: Display path for UI, or None if no file uploaded
        """
        if not file_path:
            return None

        source = Path(file_path)
        timestamp = int(time.time())

        # Save original file with proper suffix
        suffix = source.suffix.lower()
        saved_path = self.upload_dir / f"upload_{timestamp}{suffix}"
        shutil.copy2(file_path, saved_path)  # Use file_path directly instead of source
        self.original_file_path = str(saved_path)

        # Handle DICOM conversion for display only
        if suffix == ".dcm":
            output, _ = self.tools_dict["DicomProcessorTool"]._run(str(saved_path))
            self.display_file_path = output["image_path"]
        else:
            self.display_file_path = str(saved_path)

        # MediBridge safety gate (upload time): reject non-X-ray images
        # immediately, before they are ever displayed or analyzed. Validation
        # runs on the display path so DICOM files are checked after conversion.
        is_xray, reason = is_likely_xray(self.display_file_path)
        if not is_xray:
            # Roll back so nothing downstream sees the rejected file.
            self.original_file_path = None
            self.display_file_path = None
            try:
                saved_path.unlink()
            except OSError:
                pass
            gr.Warning(
                f"Upload rejected — this does not appear to be a chest X-ray. {reason} "
                "Please upload a valid chest X-ray image."
            )
            return None

        return self.display_file_path

    def add_message(
        self, message: str, display_image: str, history: List[dict]
    ) -> Tuple[List[dict], gr.Textbox]:
        """
        Add a new message to the chat history.

        Args:
            message (str): Text message to add
            display_image (str): Path to image being displayed
            history (List[dict]): Current chat history

        Returns:
            Tuple[List[dict], gr.Textbox]: Updated history and textbox component
        """
        image_path = self.original_file_path or display_image
        if image_path is not None:
            history.append({"role": "user", "content": {"path": image_path}})
        if message is not None:
            history.append({"role": "user", "content": message})
        return history, gr.Textbox(value=message, interactive=False)

    async def process_message(
        self,
        message: str,
        display_image: Optional[str],
        chat_history: List[ChatMessage],
        language: str = "English",
    ) -> AsyncGenerator[Tuple[List[ChatMessage], Optional[str], str], None]:
        """
        Process a message and generate responses.

        The text portion of the user's query is rewritten by MediBridge's
        patient-friendly wrapper before reaching the agent. The agent's final
        natural-language reply is translated to `language`, logged to the
        audit DB, and (if Telegram env vars are set) pushed to Telegram.
        Image upload + tool streaming behavior is preserved unchanged.

        Args:
            message (str): User message to process
            display_image (Optional[str]): Path to currently displayed image
            chat_history (List[ChatMessage]): Current chat history
            language (str): Target language for response (English / Hindi / Telugu / Kannada)

        Yields:
            Tuple[List[ChatMessage], Optional[str], str]: Updated chat history, display path, and empty string
        """
        chat_history = chat_history or []

        # Initialize thread if needed
        if not self.current_thread_id:
            self.current_thread_id = str(time.time())

        # MediBridge safety gate: reject non-X-ray images before they reach
        # the diagnostic CNNs (DenseNet-121, PSPNet). Without this, the models
        # confidently produce disease probabilities for cat photos, documents,
        # screenshots, etc., which is unsafe for a patient-facing tool.
        validation_path = self.original_file_path or display_image
        if validation_path:
            is_xray, reason = is_likely_xray(validation_path)
            if not is_xray:
                error_message = (
                    "⚠️ The uploaded image does not appear to be a chest X-ray.\n\n"
                    f"Reason: {reason}\n\n"
                    "This system is specifically designed for chest X-ray "
                    "interpretation. Please upload a valid chest X-ray image "
                    "and try again.\n\n"
                    "If you believe this is a valid X-ray that was incorrectly "
                    "rejected, please consult a medical professional rather than "
                    "relying on AI analysis."
                )
                translated_error = translate(error_message, language)
                chat_history.append(
                    ChatMessage(role="assistant", content=translated_error)
                )
                try:
                    log_query(
                        query=message or "",
                        response=translated_error,
                        language=language,
                    )
                except Exception:
                    # Audit failures must not break the user-facing chat.
                    pass
                yield chat_history, self.display_file_path, "", gr.update()
                return

        # MediBridge step 1: wrap the raw user query with the patient-friendly preamble.
        # We keep `original_query` around so the audit log records what the user
        # actually typed, not the rewritten prompt.
        original_query = message or ""
        wrapped_message = make_patient_friendly(message) if message else None

        messages = []
        image_path = self.original_file_path or display_image
        if image_path is not None:
             # Send only file path to tools
           messages.append(
                {
            "role": "user",
            "content": f"image_path: {image_path}"
        }
       
        )
        if wrapped_message is not None:
            messages.append(
                {"role": "user", "content": [{"type": "text", "text": wrapped_message}]}
            )

        last_assistant_text = ""
        last_heatmap_path: Optional[str] = None
        try:
            run_config = {
                "configurable": {"thread_id": self.current_thread_id},
                "recursion_limit": getattr(self.agent, "max_iterations", 25),
            }
            for event in self.agent.workflow.stream(
                {"messages": messages}, run_config
            ):
                if isinstance(event, dict):
                    if "process" in event:
                        content = event["process"]["messages"][-1].content
                        if content:
                            content = re.sub(r"temp/[^\s]*", "", content)
                            # MediBridge step 3: translate assistant text into target language
                            translated = translate(content, language)
                            last_assistant_text = translated
                            chat_history.append(
                                ChatMessage(role="assistant", content=translated)
                            )
                            yield chat_history, self.display_file_path, "", gr.update()

                    elif "execute" in event:
                        for message in event["execute"]["messages"]:
                            tool_name = message.name
                            tool_result = eval(message.content)[0]

                            if tool_result:
                                metadata = {"title": f"🖼️ Image from tool: {tool_name}"}
                                formatted_result = " ".join(
                                    line.strip() for line in str(tool_result).splitlines()
                                ).strip()
                                metadata["description"] = formatted_result
                                chat_history.append(
                                    ChatMessage(
                                        role="assistant",
                                        content=formatted_result,
                                        metadata=metadata,
                                    )
                                )

                            # For image_visualizer + heatmap_visualizer, surface the
                            # produced image in the chat and as the side-panel display.
                            # MediBridge: heatmap_visualizer is the Grad-CAM explainability
                            # tool — its path is also captured for the audit log.
                            if tool_name in ("image_visualizer", "heatmap_visualizer"):
                                self.display_file_path = tool_result["image_path"]
                                if tool_name == "heatmap_visualizer":
                                    last_heatmap_path = tool_result["image_path"]
                                chat_history.append(
                                    ChatMessage(
                                        role="assistant",
                                        content={"path": self.display_file_path},
                                    )
                                )

                            yield chat_history, self.display_file_path, "", gr.update()

        except Exception as e:
            chat_history.append(
                ChatMessage(
                    role="assistant", content=f"❌ Error: {str(e)}", metadata={"title": "Error"}
                )
            )
            yield chat_history, self.display_file_path, "", gr.update()

        # MediBridge voice: record the final response + language unconditionally
        # so the TTS step (chained after this handler) can speak it. Done here
        # rather than inside the confidence block, which only runs when an image
        # is present.
        self.last_response_text = last_assistant_text
        self.last_language = language

        # MediBridge: run DenseNet-121 confidence display after agent response
        confidence_html = ""
        if image_path and last_assistant_text:
            try:
                disease_probs = get_disease_probabilities(image_path)
                self.last_disease_probs = disease_probs
                self.last_explanation = last_assistant_text
                self.last_language = language
                confidence_html = format_as_html(disease_probs)
            except Exception:
                confidence_html = ""
        yield chat_history, self.display_file_path, "", confidence_html

        # MediBridge steps 1 (log) + 4 (Telegram) — run after the full stream so the
        # audit row reflects the final translated response. send_telegram is a no-op
        # when TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID are not configured.
        if original_query and last_assistant_text:
            try:
                log_query(
                    query=original_query,
                    response=last_assistant_text,
                    language=language,
                    heatmap_path=last_heatmap_path,
                )
                send_telegram(last_assistant_text)
            except Exception:
                # Audit/notification failures must not break the user-facing chat.
                pass


def create_demo(agent, tools_dict):
    """
    Create a Gradio demo interface for the medical AI agent.

    Args:
        agent: The medical AI agent to handle requests
        tools_dict (dict): Dictionary of available tools for image processing

    Returns:
        gr.Blocks: Gradio Blocks interface
    """
    interface = ChatInterface(agent, tools_dict)

    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        with gr.Column():
            gr.Markdown(
                """
            # 🏥 MedRAX + MediBridge
            Patient-facing medical reasoning agent for chest X-ray
            *MedRAX (Fallahpour et al., ICML 2025) wrapped with MediBridge for layperson-friendly, multilingual responses.*
            """
            )

            # MediBridge: language dropdown — value is passed into process_message
            language_selector = gr.Dropdown(
                choices=list(SUPPORTED_LANGUAGES.keys()),
                value="English",
                label="Response language",
                interactive=True,
            )

            # MediBridge voice: master toggle. Off by default so the default
            # experience is the unchanged text-only flow. When on, the mic input
            # and the TTS playback components below become visible.
            voice_mode_toggle = gr.Checkbox(
                value=False,
                label="🎙️ Enable Voice Mode",
                info="Speak your question and hear the response read aloud in the selected language.",
            )

            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        [],
                        height=800,
                        container=True,
                        show_label=True,
                        elem_classes="chat-box",
                        type="messages",
                        label="Agent",
                        avatar_images=(
                            None,
                            "assets/medrax_logo.jpg",
                        ),
                    )
                    # MediBridge: confidence display — raw DenseNet-121 outputs
                    confidence_output = gr.HTML(
                        value="",
                        label="Model Confidence Scores",
                    )
                    # MediBridge voice: TTS playback of the response. Hidden until
                    # Voice Mode is enabled; autoplay so it speaks automatically.
                    voice_output = gr.Audio(
                        label="🔊 Voice Response",
                        type="filepath",
                        autoplay=True,
                        visible=False,
                        interactive=False,
                    )
                    with gr.Row():
                        with gr.Column(scale=3):
                            txt = gr.Textbox(
                                show_label=False,
                                placeholder="Ask about the X-ray...",
                                container=False,
                            )
                    # MediBridge voice: microphone input. Hidden until Voice Mode
                    # is enabled. On stop-recording it transcribes into the textbox
                    # above; the user reviews the text and submits manually.
                    voice_input = gr.Audio(
                        sources=["microphone"],
                        type="filepath",
                        label="🎤 Tap to speak your question",
                        visible=False,
                    )

                with gr.Column(scale=3):
                    image_display = gr.Image(
                        label="Image", type="filepath", height=700, container=True
                    )
                    with gr.Row():
                        upload_button = gr.UploadButton(
                            "📎 Upload X-Ray",
                            file_types=["image"],
                        )
                        dicom_upload = gr.UploadButton(
                            "📄 Upload DICOM",
                            file_types=["file"],
                        )
                    with gr.Row():
                        clear_btn = gr.Button("Clear Chat")
                        new_thread_btn = gr.Button("New Thread")
                    # MediBridge: PDF report generation
                    pdf_btn = gr.Button(
                        "Download Clinical Report",
                        variant="primary",
                    )
                    pdf_output = gr.File(
                        label="Generated Report",
                        visible=True,
                    )

        # Event handlers
        def clear_chat():
            interface.original_file_path = None
            interface.display_file_path = None
            return [], None

        def new_thread():
            interface.current_thread_id = str(time.time())
            return [], interface.display_file_path

        def handle_file_upload(file):
            return interface.handle_upload(file.name)

        # MediBridge voice: show/hide the mic + playback components with the toggle.
        def toggle_voice_mode(enabled):
            return gr.update(visible=enabled), gr.update(visible=enabled)

        voice_mode_toggle.change(
            toggle_voice_mode,
            inputs=[voice_mode_toggle],
            outputs=[voice_input, voice_output],
        )

        # MediBridge voice: transcribe a recording into the textbox. Manual submit
        # is intentional — the user verifies the transcription before sending.
        def transcribe_voice(audio_path, language):
            if not audio_path:
                return gr.update()
            code = SUPPORTED_LANGUAGES.get(language, language)
            text = transcribe_audio(audio_path, code)
            if not text:
                # Leave whatever the user already typed untouched on failure.
                return gr.update()
            return text

        voice_input.stop_recording(
            transcribe_voice,
            inputs=[voice_input, language_selector],
            outputs=[txt],
        )

        # MediBridge voice: speak the final response after the stream completes.
        # Reads the response text/language stored on the interface during
        # process_message. No-op (and unchanged playback) when voice mode is off.
        def generate_voice_output(voice_enabled):
            if not voice_enabled:
                return gr.update()
            text = interface.last_response_text
            language = interface.last_language
            if not text:
                return gr.update()
            audio_path = generate_voice_response(text, language)
            if not audio_path:
                return gr.update()
            return audio_path

        chat_msg = txt.submit(
            interface.add_message, inputs=[txt, image_display, chatbot], outputs=[chatbot, txt]
        )
        bot_msg = chat_msg.then(
            interface.process_message,
            inputs=[txt, image_display, chatbot, language_selector],
            outputs=[chatbot, image_display, txt, confidence_output],
        )
        bot_msg.then(lambda: gr.Textbox(interactive=True), None, [txt])
        # Chain TTS after the response stream finishes.
        bot_msg.then(
            generate_voice_output,
            inputs=[voice_mode_toggle],
            outputs=[voice_output],
        )

        upload_button.upload(handle_file_upload, inputs=upload_button, outputs=image_display)

        dicom_upload.upload(handle_file_upload, inputs=dicom_upload, outputs=image_display)

        clear_btn.click(clear_chat, outputs=[chatbot, image_display])
        new_thread_btn.click(new_thread, outputs=[chatbot, image_display])

        def generate_report():
            if not interface.last_disease_probs or not interface.last_explanation:
                return None
            image_path = interface.original_file_path or interface.display_file_path
            if not image_path:
                return None
            pdf_path = generate_pdf_report(
                image_path=image_path,
                explanation=interface.last_explanation,
                disease_probs=interface.last_disease_probs,
                language=interface.last_language,
            )
            return pdf_path

        pdf_btn.click(generate_report, outputs=[pdf_output])

        # MediBridge: footer disclaimer — subtle, always visible
        gr.HTML('''
        <div style="
            text-align: center;
            padding: 12px;
            margin-top: 16px;
            font-size: 11px;
            color: #7F8C8D;
            border-top: 1px solid #E0E6ED;
        ">
            MediBridge is built on top of MedRAX (Fallahpour et al., ICML 2025).<br>
            Outputs are for informational purposes only. Not a substitute for
            professional medical advice, diagnosis, or treatment.
        </div>
        ''')

    return demo

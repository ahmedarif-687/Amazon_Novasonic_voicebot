import os
from dotenv import load_dotenv
import asyncio
import base64
import json
import uuid
import pyaudio
from datetime import datetime, timezone

# Import AWS SDK components
from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient, InvokeModelWithBidirectionalStreamOperationInput
from aws_sdk_bedrock_runtime.models import InvokeModelWithBidirectionalStreamInputChunk, BidirectionalInputPayloadPart
from aws_sdk_bedrock_runtime.config import Config
from smithy_aws_core.identity import AWSCredentialsIdentity
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
import boto3

# Audio configuration
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK_SIZE = 1024

load_dotenv()


class RefreshableCredentialsResolver:
    """Credentials resolver that gets fresh credentials from environment."""
    
    def __init__(self):
        # Load environment variables with both upper and lower case support
        load_dotenv(override=True)
        
    def _get_credentials(self):
        """Get credentials from environment variables."""
        # Try uppercase first (standard), then lowercase
        access_key = os.getenv('AWS_ACCESS_KEY_ID') or os.getenv('aws_access_key_id')
        secret_key = os.getenv('AWS_SECRET_ACCESS_KEY') or os.getenv('aws_secret_access_key')
        session_token = os.getenv('AWS_SESSION_TOKEN') or os.getenv('aws_session_token')
        
        if not access_key or not secret_key:
            raise ValueError("AWS credentials not found in environment variables")
        
        return access_key, secret_key, session_token
    
    async def get_identity(self, **kwargs):
        """Get AWS credentials from environment."""
        access_key, secret_key, session_token = self._get_credentials()
        
        return AWSCredentialsIdentity(
            access_key_id=access_key,
            secret_access_key=secret_key,
            session_token=session_token
        )


class SimpleNovaSonic:
    def __init__(self, model_id='amazon.nova-sonic-v1:0', region='us-east-1'):
        self.model_id = model_id
        self.region = region
        self.client = None
        self.stream = None
        self.response = None
        self.is_active = False
        self.prompt_name = str(uuid.uuid4())
        self.content_name = str(uuid.uuid4())
        self.audio_content_name = str(uuid.uuid4())
        self.audio_queue = asyncio.Queue()
        self.display_assistant_text = False
        self.role = None
        self.stream_lock = asyncio.Lock()
        self.credentials_resolver = RefreshableCredentialsResolver()

    def _initialize_client(self):
        """Initialize the Bedrock client."""
        print("Initializing Bedrock client...")
        config = Config(
            region=self.region,
            aws_credentials_identity_resolver=self.credentials_resolver
        )
        self.client = BedrockRuntimeClient(config=config)
        print(f"✓ Client initialized for region: {self.region}")
    
    async def send_event(self, event_json):
        """Send an event to the stream with error handling."""
        try:
            async with self.stream_lock:
                if not self.is_active or not self.stream:
                    return False
                
                event = InvokeModelWithBidirectionalStreamInputChunk(
                    value=BidirectionalInputPayloadPart(bytes_=event_json.encode('utf-8'))
                )
                await self.stream.input_stream.send(event)
                return True
        except Exception as e:
            if self.is_active:
                print(f"\n⚠ Error sending event: {e}")
            return False

    async def start_session(self):
        """Start a new session with Nova Sonic."""
        print("\n=== Starting Nova Sonic Session ===")
        
        if not self.client:
            self._initialize_client()
        
        print(f"Creating bidirectional stream for model: {self.model_id}")
        print("(This may take 10-30 seconds...)")
        
        try:
            # Initialize the stream with timeout
            self.stream = await asyncio.wait_for(
                self.client.invoke_model_with_bidirectional_stream(
                    InvokeModelWithBidirectionalStreamOperationInput(model_id=self.model_id)
                ),
                timeout=45.0
            )
            self.is_active = True
            print("✓ Stream initialized successfully")
            
        except asyncio.TimeoutError:
            print("\n✗ TIMEOUT: Stream initialization took too long")
            print("\nPossible causes:")
            print("1. Nova Sonic model access not granted in AWS Bedrock console")
            print("2. Model not available in your region")
            print("3. Network issues")
            print("\nPlease check AWS Console → Bedrock → Model access")
            print("Verify 'amazon.nova-sonic-v1:0' shows 'Access granted'")
            raise
        except Exception as e:
            print(f"\n✗ Failed to initialize stream: {e}")
            raise
        
        # Send session start event
        print("Sending session start...")
        session_start = {
            "event": {
                "sessionStart": {
                    "inferenceConfiguration": {
                        "maxTokens": 1024,
                        "topP": 0.9,
                        "temperature": 0.7
                    }
                }
            }
        }
        success = await self.send_event(json.dumps(session_start))
        if not success:
            raise Exception("Failed to send session start")
        
        # Send prompt start event
        prompt_start = {
            "event": {
                "promptStart": {
                    "promptName": self.prompt_name,
                    "textOutputConfiguration": {
                        "mediaType": "text/plain"
                    },
                    "audioOutputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": 24000,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "voiceId": "matthew",
                        "encoding": "base64",
                        "audioType": "SPEECH"
                    }
                }
            }
        }
        success = await self.send_event(json.dumps(prompt_start))
        if not success:
            raise Exception("Failed to send prompt start")
        
        # Send system prompt
        text_content_start = {
            "event": {
                "contentStart": {
                    "promptName": self.prompt_name,
                    "contentName": self.content_name,
                    "type": "TEXT",
                    "interactive": False,
                    "role": "SYSTEM",
                    "textInputConfiguration": {
                        "mediaType": "text/plain"
                    }
                }
            }
        }
        await self.send_event(json.dumps(text_content_start))
        
        system_prompt = ("You are a friendly assistant names ahmed.First introduce yourself. The user and you will engage in a spoken dialog "
                        "exchanging the transcripts of a natural real-time conversation. Keep your responses short, "
                        "generally two or three sentences for chatty scenarios.End the call after hearing goodbye")
        
        text_input = {
            "event": {
                "textInput": {
                    "promptName": self.prompt_name,
                    "contentName": self.content_name,
                    "content": system_prompt
                }
            }
        }
        await self.send_event(json.dumps(text_input))
        
        text_content_end = {
            "event": {
                "contentEnd": {
                    "promptName": self.prompt_name,
                    "contentName": self.content_name
                }
            }
        }
        await self.send_event(json.dumps(text_content_end))
        print("✓ Session setup complete!\n")
        
        # Start processing responses
        self.response = asyncio.create_task(self._process_responses())

    async def start_audio_input(self):
        """Start audio input stream."""
        audio_content_start = {
            "event": {
                "contentStart": {
                    "promptName": self.prompt_name,
                    "contentName": self.audio_content_name,
                    "type": "AUDIO",
                    "interactive": True,
                    "role": "USER",
                    "audioInputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": 16000,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "audioType": "SPEECH",
                        "encoding": "base64"
                    }
                }
            }
        }
        await self.send_event(json.dumps(audio_content_start))
    
    async def send_audio_chunk(self, audio_bytes):
        """Send an audio chunk to the stream."""
        if not self.is_active:
            return False
        
        blob = base64.b64encode(audio_bytes).decode('utf-8')
        audio_event = {
            "event": {
                "audioInput": {
                    "promptName": self.prompt_name,
                    "contentName": self.audio_content_name,
                    "content": blob
                }
            }
        }
        return await self.send_event(json.dumps(audio_event))
    
    async def end_audio_input(self):
        """End audio input stream."""
        audio_content_end = {
            "event": {
                "contentEnd": {
                    "promptName": self.prompt_name,
                    "contentName": self.audio_content_name
                }
            }
        }
        await self.send_event(json.dumps(audio_content_end))

    async def end_session(self):
        """End the session."""
        if not self.is_active:
            return
        
        print("\nEnding session...")
        self.is_active = False
        
        try:
            async with self.stream_lock:
                if self.stream:
                    prompt_end = {
                        "event": {
                            "promptEnd": {
                                "promptName": self.prompt_name
                            }
                        }
                    }
                    await self.send_event(json.dumps(prompt_end))
                    
                    session_end = {
                        "event": {
                            "sessionEnd": {}
                        }
                    }
                    await self.send_event(json.dumps(session_end))
                    
                    await asyncio.sleep(0.5)  # Give time for final messages
                    await self.stream.input_stream.close()
        except Exception as e:
            print(f"⚠ Error during session cleanup: {e}")
    
    async def _process_responses(self):
        """Process responses from the stream."""
        try:
            while self.is_active:
                try:
                    output = await asyncio.wait_for(self.stream.await_output(), timeout=1.0)
                    result = await output[1].receive()
                    
                    if result.value and result.value.bytes_:
                        response_data = result.value.bytes_.decode('utf-8')
                        json_data = json.loads(response_data)
                        
                        if 'event' in json_data:
                            # Handle content start event
                            if 'contentStart' in json_data['event']:
                                content_start = json_data['event']['contentStart']
                                self.role = content_start.get('role')
                                
                                # Check for speculative content
                                if 'additionalModelFields' in content_start:
                                    additional_fields = json.loads(content_start['additionalModelFields'])
                                    if additional_fields.get('generationStage') == 'SPECULATIVE':
                                        self.display_assistant_text = True
                                    else:
                                        self.display_assistant_text = False
                            
                            # Handle text output event
                            elif 'textOutput' in json_data['event']:
                                text = json_data['event']['textOutput']['content']
                                
                                if self.role == "ASSISTANT" and self.display_assistant_text:
                                    print(f"Assistant: {text}", end='', flush=True)
                                elif self.role == "USER":
                                    print(f"\nUser: {text}", end='', flush=True)
                                    print()
                            
                            # Handle audio output
                            elif 'audioOutput' in json_data['event']:
                                audio_content = json_data['event']['audioOutput']['content']
                                audio_bytes = base64.b64decode(audio_content)
                                await self.audio_queue.put(audio_bytes)
                            
                            # Handle errors
                            elif 'error' in json_data['event']:
                                error = json_data['event']['error']
                                print(f"\n⚠ ERROR from API: {error}")
                                if "ExpiredToken" in str(error) or "403" in str(error):
                                    print("🔄 Session expired. Please restart the application.")
                                    self.is_active = False
                                    
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    if self.is_active:
                        print(f"\n⚠ Error receiving message: {e}")
                        if "ExpiredToken" in str(e) or "403" in str(e):
                            print("🔄 Token expired. Please restart the application.")
                            self.is_active = False
                            break
                            
        except Exception as e:
            if self.is_active:
                print(f"\n⚠ Error processing responses: {e}")

    async def play_audio(self):
        """Play audio responses."""
        p = pyaudio.PyAudio()
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=OUTPUT_SAMPLE_RATE,
            output=True
        )
        
        try:
            while self.is_active:
                try:
                    audio_data = await asyncio.wait_for(self.audio_queue.get(), timeout=0.1)
                    stream.write(audio_data)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    if self.is_active:
                        print(f"\n⚠ Error playing audio: {e}")
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()
    
    async def capture_audio(self):
        """Capture audio from microphone and send to Nova Sonic."""
        p = pyaudio.PyAudio()
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=INPUT_SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE
        )
        
        print("\n" + "="*60)
        print("🎤 READY! Speak into your microphone...")
        print("Press Enter to stop")
        print("="*60 + "\n")
        
        await self.start_audio_input()
        
        try:
            while self.is_active:
                try:
                    audio_data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    success = await self.send_audio_chunk(audio_data)
                    if not success:
                        print("\n⚠ Failed to send audio. Stopping...")
                        break
                    await asyncio.sleep(0.01)
                except Exception as e:
                    if self.is_active:
                        print(f"\n⚠ Error capturing audio: {e}")
                    break
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()
            await self.end_audio_input()


async def main():
    print("\n" + "="*60)
    print("       AMAZON NOVA SONIC - SPEECH TO SPEECH")
    print("="*60)
    
    # Verify AWS credentials from environment
    load_dotenv(override=True)
    
    access_key = os.getenv('AWS_ACCESS_KEY_ID') or os.getenv('aws_access_key_id')
    secret_key = os.getenv('AWS_SECRET_ACCESS_KEY') or os.getenv('aws_secret_access_key')
    session_token = os.getenv('AWS_SESSION_TOKEN') or os.getenv('aws_session_token')
    region = os.getenv('AWS_DEFAULT_REGION') or os.getenv('aws_default_region') or 'us-east-1'
    
    if not access_key or not secret_key:
        print(f"\n✗ ERROR: AWS credentials not found in .env file")
        print("\nYour .env file should contain:")
        print("AWS_ACCESS_KEY_ID=your_key")
        print("AWS_SECRET_ACCESS_KEY=your_secret")
        print("AWS_SESSION_TOKEN=your_token (if using temporary credentials)")
        print("AWS_DEFAULT_REGION=us-east-1")
        return
    
    print(f"\n✓ AWS Credentials loaded from .env")
    print(f"✓ Access Key: {access_key[:10]}...")
    if session_token:
        print(f"✓ Session Token: {session_token[:20]}...")
    print(f"✓ Region: {region}")
    
    # Create Nova Sonic client
    nova_client = SimpleNovaSonic(region=region)
    
    try:
        # Start session
        await nova_client.start_session()
        
        # Start audio playback task
        playback_task = asyncio.create_task(nova_client.play_audio())
        
        # Start audio capture task
        capture_task = asyncio.create_task(nova_client.capture_audio())
        
        # Wait for user to press Enter to stop
        await asyncio.get_event_loop().run_in_executor(None, input)
        
        print("\n\n🛑 Shutting down...")
        nova_client.is_active = False
        
        # Wait a bit for tasks to notice the flag
        await asyncio.sleep(0.5)
        
        # Cancel tasks
        for task in [playback_task, capture_task]:
            if not task.done():
                task.cancel()
        await asyncio.gather(playback_task, capture_task, return_exceptions=True)
        
        # Cancel response processor
        if nova_client.response and not nova_client.response.done():
            nova_client.response.cancel()
            await asyncio.gather(nova_client.response, return_exceptions=True)
        
        # End session
        await nova_client.end_session()
        
        print("\n" + "="*60)
        print("       Session ended successfully")
        print("="*60 + "\n")
        
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
        nova_client.is_active = False
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        nova_client.is_active = False


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Exiting...")
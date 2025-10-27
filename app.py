import gradio as gr
from huggingface_hub import InferenceClient, get_token
import json
import csv
import io
import os

class DAOAnalyzer:
    """Core analyzer class for DAO proposal data processing"""
    
    def __init__(self, hf_token):
        self.client = InferenceClient(token=hf_token, model="openai/gpt-oss-20b")
        self.proposals = []
        self.discussions = []
        self.voting_data = []
    
    def parse_files(self, files):
        """Parse uploaded files and categorize data"""
        self.proposals = []
        self.discussions = []
        self.voting_data = []
        
        if not files:
            return "No files uploaded"
        
        for file in files:
            try:
                filename = file.name if hasattr(file, 'name') else str(file)
                
                # Read file content safely
                if hasattr(file, 'read'):
                    content = file.read()
                    content = content.decode('utf-8') if isinstance(content, bytes) else content
                else:
                    with open(file, 'r', encoding='utf-8') as f:
                        content = f.read()
                
                # Parse based on file type
                if filename.endswith('.txt'):
                    self.proposals.append({"text": content, "source": filename})
                    
                elif filename.endswith('.json'):
                    data = json.loads(content)
                    if isinstance(data, list):
                        self.proposals.extend(data)
                    else:
                        self.proposals.append(data)
                        
                elif filename.endswith('.csv'):
                    reader = csv.DictReader(io.StringIO(content))
                    for row in reader:
                        # Categorize CSV rows by content
                        if 'votes_for' in row or 'votes_against' in row:
                            self.voting_data.append(row)
                        elif 'discussion' in row or 'comment' in row:
                            self.discussions.append(row)
                        else:
                            self.proposals.append(row)
                            
            except Exception as e:
                return f"Error parsing {filename}: {str(e)}"
        
        return f"Loaded: {len(self.proposals)} proposals, {len(self.discussions)} discussions, {len(self.voting_data)} voting records"
    
    def generate_analysis_prompt(self):
        """Generate comprehensive analysis prompt from loaded data"""
        
        # Build data summary
        data_summary = f"""
Data Overview:
- Proposals: {len(self.proposals)} {'(No data provided)' if not self.proposals else ''}
- Discussions: {len(self.discussions)} {'(No data provided)' if not self.discussions else ''}
- Voting Data: {len(self.voting_data)} {'(No data provided)' if not self.voting_data else ''}
"""
        
        # Add sample data for context (first 3 items of each type)
        if self.proposals:
            data_summary += "\n=== PROPOSALS ===\n"
            for i, prop in enumerate(self.proposals[:3]):
                text = json.dumps(prop)[:400] if isinstance(prop, dict) else str(prop)[:400]
                data_summary += f"\nProposal {i+1}: {text}...\n"
        
        if self.discussions:
            data_summary += "\n=== DISCUSSIONS ===\n"
            for i, disc in enumerate(self.discussions[:3]):
                text = json.dumps(disc)[:300] if isinstance(disc, dict) else str(disc)[:300]
                data_summary += f"\nDiscussion {i+1}: {text}...\n"
        
        if self.voting_data:
            data_summary += "\n=== VOTING DATA ===\n"
            for i, vote in enumerate(self.voting_data[:3]):
                text = json.dumps(vote)[:200] if isinstance(vote, dict) else str(vote)[:200]
                data_summary += f"\nVote {i+1}: {text}...\n"
        
        # Complete analysis prompt with structured sections
        return f"""Analyze the following DAO treasury proposal data:

{data_summary}

Provide structured analysis:

## SUMMARY OF ANALYSIS
{'(No data provided)' if not self.proposals else '[Comprehensive summary of key findings]'}

## EFFECTIVE TOPICS
{'(No data provided)' if not self.proposals else '[Strategies with strong support, high participation, positive outcomes]'}

## INEFFECTIVE TOPICS
{'(No data provided)' if not self.proposals else '[Failed strategies, low engagement, conflicts with reasons]'}

## CONFLICT INDICATORS
{'(No data provided)' if not self.discussions else '[Conflicts of interest, stakeholder tensions, divisive patterns]'}

## SUGGESTED STRATEGIES (2-3 Recommendations)
[Data-driven strategy recommendations]

## COMMUNITY PATTERNS
{'(No data provided)' if not self.discussions else '[Engagement patterns, time bias, sentiment trends]'}

## KEY METRICS
{'(No data provided)' if not self.voting_data else '[Participation rates, approval ratios, turnout, success rates]'}

Focus on identifying both community-preferred and real-effective strategies with measurable success.
"""


def get_hf_token(request: gr.Request):
    """Extract HuggingFace token from request"""
    # Method 1: Try to get from request oauth_info
    try:
        if hasattr(request, 'request'):
            # In newer Gradio versions
            oauth_token = request.request.session.get('oauth_info', {}).get('access_token')
            if oauth_token:
                return oauth_token
    except:
        pass
    
    # Method 2: Try username attribute (user is logged in)
    try:
        if hasattr(request, 'username') and request.username:
            # When user is logged in, we can use their token
            # This works in Hugging Face Spaces
            from huggingface_hub import get_token
            token = get_token()
            if token:
                return token
    except:
        pass
    
    # Method 3: Environment variable (for Spaces without login or local dev)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token
    
    # Method 4: Try headers (API access)
    try:
        if hasattr(request, 'headers'):
            auth_header = request.headers.get("authorization", "")
            if auth_header.startswith("Bearer "):
                return auth_header[7:]
    except:
        pass
    
    return None


def analyze_dao_data(files, text_input, request: gr.Request, progress=gr.Progress()):
    """Main analysis function - processes files and/or text input"""
    
    # Validation
    if not files and not text_input:
        return "ERROR: No data provided. Please upload files or paste text."
    
    # Get token
    token = get_hf_token(request)
    if not token:
        return "ERROR: Authentication required. Please log in using the button at the top, or set HF_TOKEN environment variable in your Space settings."
    
    try:
        # Parse files and text
        progress(0.2, desc="Parsing data...")
        analyzer = DAOAnalyzer(token)
        
        # Handle text input
        if text_input and text_input.strip():
            analyzer.proposals.append({"text": text_input, "source": "Direct Input"})
        
        # Handle file uploads
        if files:
            parse_result = analyzer.parse_files(files)
            if "Error" in parse_result:
                return f"ERROR: {parse_result}"
        
        # Check if we have any data
        total_items = len(analyzer.proposals) + len(analyzer.discussions) + len(analyzer.voting_data)
        if total_items == 0:
            return "ERROR: No valid data found. Please check your input."
        
        parse_summary = f"Loaded: {len(analyzer.proposals)} proposals, {len(analyzer.discussions)} discussions, {len(analyzer.voting_data)} voting records"
        
        # Generate analysis
        progress(0.4, desc="Generating analysis...")
        analysis_prompt = analyzer.generate_analysis_prompt()
        
        progress(0.6, desc="Running AI analysis...")
        
        # Call LLM
        messages = [
            {"role": "system", "content": "You are an AI assistant helping DAO contributors analyze treasury proposals and generate prompts for new proposals. Focus on structured summaries, identifying effective strategies, detecting conflicts, and suggesting prompts for external LLMs, including both community-preferred and data-backed real-effective strategies. Consider community engagement, voting outcomes, and historical performance data."},
            {"role": "user", "content": analysis_prompt}
        ]
        
        response = ""
        for message in analyzer.client.chat_completion(
            messages,
            max_tokens=2048,
            stream=True,
            temperature=0.7,
            top_p=0.95
        ):
            choices = message.choices
            token_text = ""
            if len(choices) and choices[0].delta.content:
                token_text = choices[0].delta.content
                response += token_text
        
        progress(1.0, desc="Complete!")
        return f"**{parse_summary}**\n\n---\n\n{response}"
    
    except Exception as e:
        return f"ERROR: {str(e)}"


def generate_prompt_builder(strategy_type, goal, time_horizon, tone, stakeholders, evaluation_metric):
    """Generate optimized prompt for external LLMs"""
    
    # Validation
    if not goal or not goal.strip():
        return "ERROR: Please provide a goal."
    
    if not stakeholders or not stakeholders.strip():
        stakeholders = "All DAO members and token holders"
    
    # Build structured prompt
    return f"""# DAO Treasury Proposal Generation Prompt

Create a comprehensive DAO treasury proposal:

**Goal:** {goal}
**Strategy Type:** {strategy_type}
**Time Horizon:** {time_horizon}
**Tone:** {tone}
**Target Stakeholders:** {stakeholders}
**Evaluation Metric:** {evaluation_metric}

---

## Required Elements:

### 1. Executive Summary
Articulate treasury objectives aligned with {time_horizon} strategy.

### 2. Strategic Rationale
Explain why {strategy_type} is optimal for the stated goal.

### 3. Implementation Plan
- Specific mechanisms for {strategy_type}
- Timeline and milestones
- Resource allocation

### 4. Stakeholder Impact
Detail effects on {stakeholders} and address concerns.

### 5. Success Metrics
Define measurable outcomes based on {evaluation_metric}:
- Baseline metrics
- Target goals
- Evaluation frequency

### 6. Risk Assessment
- Potential conflicts of interest
- Proactive concern addressing
- Mitigation strategies

### 7. Transparency & Reporting
- Clear reporting framework
- Update frequency
- Public accountability mechanisms

### 8. Community Engagement
Balance community preferences with data-backed effectiveness using {tone} approach.

---

**Requirements:**
- Comprehensive, actionable proposal
- Data-driven justifications
- Clear call-to-action
- Transparent trade-offs
"""


def generate_real_effective_prompt(analysis_context, request: gr.Request):
    """Generate prompt for discovering data-backed effective strategies"""
    
    # Get token
    token = get_hf_token(request)
    if not token:
        return "ERROR: Authentication required. Please log in using the button at the top, or set HF_TOKEN environment variable."
    
    if not analysis_context or not analysis_context.strip():
        return "ERROR: Please provide analysis context from 'Upload & Analyze' tab."
    
    # Build research prompt
    research_prompt = f"""# Real-Effective DAO Strategy Research

Based on this DAO analysis data:

{analysis_context[:2000]}...

## Research Objective
Discover REAL-EFFECTIVE treasury strategies (data-backed, measurable) independent of community perception.

## Framework:

### 1. Quantifiable Metrics
Identify strategies with proven impact on:
- TVL growth rate
- Token price stability
- Treasury runway
- Governance participation
- Implementation success

### 2. Hidden Patterns
- Strategies succeeding despite skepticism
- Correlation between characteristics and outcomes
- Time-delayed effects
- Counter-intuitive successes

### 3. Hypothesis Generation
- What predicts success beyond popularity?
- Which metrics correlate with treasury health?
- Are strategy combinations more effective?

### 4. Data Collection Methods
- On-chain data requirements
- Sentiment vs outcome correlation
- Comparative DAO analysis
- A/B testing frameworks

### 5. Theoretical vs Actual
- Predicted vs realized outcomes
- Short-term sentiment vs long-term results
- Stated vs measurable achievements

### 6. Overlooked Strategies
- Low engagement but strong results
- Rejected due to misunderstanding
- Promising in other DAOs

## Output
Structured research prompt for external LLMs focusing on measurable, data-driven effectiveness.
"""
    
    try:
        # Generate using LLM
        client = InferenceClient(token=token, model="openai/gpt-oss-20b")
        messages = [
            {"role": "system", "content": "You are an AI assistant helping DAO contributors analyze treasury proposals and generate prompts for new proposals. Focus on structured summaries, identifying effective strategies, detecting conflicts, and suggesting prompts for external LLMs, including both community-preferred and data-backed real-effective strategies. Consider community engagement, voting outcomes, and historical performance data."},
            {"role": "user", "content": research_prompt}
        ]
        
        response = ""
        for message in client.chat_completion(messages, max_tokens=1536, stream=True, temperature=0.8, top_p=0.95):
            choices = message.choices
            token_text = ""
            if len(choices) and choices[0].delta.content:
                token_text = choices[0].delta.content
                response += token_text
        
        return response
    
    except Exception as e:
        return f"ERROR: {str(e)}"


def generate_persuasion_prompt(effective_strategies, community_preferences, request: gr.Request):
    """Generate prompt for community persuasion messaging"""
    
    # Get token
    token = get_hf_token(request)
    if not token:
        return "ERROR: Authentication required. Please log in using the button at the top, or set HF_TOKEN environment variable."
    
    if not effective_strategies or not effective_strategies.strip():
        return "ERROR: Provide effective strategies."
    
    if not community_preferences or not community_preferences.strip():
        return "ERROR: Provide community preferences."
    
    # Build persuasion framework
    persuasion_prompt = f"""# Community Persuasion Strategy

## Context

**Real-Effective Strategies:**
{effective_strategies}

**Community Preferences:**
{community_preferences}

## Objective
Bridge gap between data-backed strategies and community preferences.

## Framework:

### 1. Value Alignment
- Connect data to community goals
- Frame effectiveness in shared priorities
- Show effective ≠ unpopular

### 2. Narrative Building
- Success stories from similar DAOs
- Before/after scenarios with metrics
- Future vision incorporating data and values

### 3. Risk Mitigation
- Acknowledge concerns
- Concrete risk management
- Rollback mechanisms

### 4. Social Proof
- Case studies from respected projects
- Expert endorsements
- Historical transition data

### 5. Incremental Adoption
- Pilot programs (low-risk)
- Milestone-based rollout
- Feedback loops
- Pause/adjust options

### 6. Transparency
- Real-time tracking dashboards
- Regular updates
- Independent audits
- Clear success/failure criteria

### 7. Inclusive Language
- Accessible terms
- "We" language (collaborative)
- Honest uncertainty
- Community input invitation

### 8. Incentive Alignment
- Direct token holder benefits
- Long-term sustainability
- Competitive positioning

## Output
Comprehensive prompt for community-facing proposal language that:
1. Respects current sentiment
2. Educates on data benefits
3. Builds consensus
4. Provides cautious adoption paths
5. Maintains transparency
"""
    
    try:
        # Generate using LLM
        client = InferenceClient(token=token, model="openai/gpt-oss-20b")
        messages = [
            {"role": "system", "content": "You are an AI assistant helping DAO contributors analyze treasury proposals and generate prompts for new proposals. Focus on structured summaries, identifying effective strategies, detecting conflicts, and suggesting prompts for external LLMs, including both community-preferred and data-backed real-effective strategies. Consider community engagement, voting outcomes, and historical performance data."},
            {"role": "user", "content": persuasion_prompt}
        ]
        
        response = ""
        for message in client.chat_completion(messages, max_tokens=1536, stream=True, temperature=0.7, top_p=0.95):
            choices = message.choices
            token_text = ""
            if len(choices) and choices[0].delta.content:
                token_text = choices[0].delta.content
                response += token_text
        
        return response
    
    except Exception as e:
        return f"ERROR: {str(e)}"


def respond(
    message,
    history: list[dict[str, str]],
    system_message,
    max_tokens,
    temperature,
    top_p,
    request: gr.Request,
):
    """Chat interface responder"""
    
    # Get token
    token = get_hf_token(request)
    if not token:
        yield "ERROR: Authentication required. Please log in using the button at the top, or set HF_TOKEN environment variable in your Space settings."
        return
    
    client = InferenceClient(token=token, model="openai/gpt-oss-20b")
    messages = [{"role": "system", "content": system_message}]
    messages.extend(history)
    messages.append({"role": "user", "content": message})
    
    response = ""
    for msg in client.chat_completion(
        messages,
        max_tokens=max_tokens,
        stream=True,
        temperature=temperature,
        top_p=top_p,
    ):
        choices = msg.choices
        token_text = ""
        if len(choices) and choices[0].delta.content:
            token_text = choices[0].delta.content
            response += token_text
        yield response


# Custom CSS
custom_css = """
.container {max-width: 1400px; margin: auto;}
.header {
    text-align: center; 
    padding: 30px; 
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
    color: white; 
    border-radius: 15px; 
    margin-bottom: 25px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
}
.header h1 {margin: 0; font-size: 2.5em; font-weight: 700;}
.header p {margin: 10px 0 0 0; font-size: 1.1em; opacity: 0.95;}
"""

# Main Interface
with gr.Blocks(css=custom_css, theme=gr.themes.Soft(), title="AI DAO Strategy Assistant") as demo:
    
    # Login button at the top
    gr.LoginButton()
    
    gr.HTML("""
        <div class="header">
            <h1>AI-Powered DAO Strategy Assistant</h1>
            <p>Analyze treasury proposals, identify effective strategies, generate optimized prompts for Jupiter DAO on Solana</p>
        </div>
    """)
    
    with gr.Tabs():
        
        # Tab 1: Upload & Analyze
        with gr.TabItem("Upload & Analyze"):
            gr.Markdown("""
            ### Upload DAO Data or Paste Text
            Upload files (.txt, .csv, .json) or paste proposal texts directly.
            AI will analyze patterns, identify effective strategies, and detect conflicts.
            """)
            
            with gr.Row():
                with gr.Column():
                    file_upload = gr.File(
                        label="Upload Files (Optional)",
                        file_count="multiple",
                        file_types=[".txt", ".csv", ".json"]
                    )
                with gr.Column():
                    text_input = gr.Textbox(
                        label="Or Paste Text Directly (Optional)",
                        placeholder="Paste proposal texts, discussions, or voting data here...",
                        lines=10
                    )
            
            analyze_btn = gr.Button("Analyze Data", variant="primary", size="lg")
            analysis_output = gr.Markdown(label="Analysis Results")
            
            analyze_btn.click(
                fn=analyze_dao_data,
                inputs=[file_upload, text_input],
                outputs=analysis_output
            )
            
            gr.Markdown("*Tip: You can upload files, paste text, or both.*")
        
        # Tab 2: Prompt Builder
        with gr.TabItem("Prompt Builder"):
            gr.Markdown("""
            ### Build Custom Proposal Prompt
            Create optimized prompts for external LLMs (GPT-4, Claude).
            """)
            
            prompt_type = gr.Radio(
                choices=["Community-Preferred Strategy", "Real-Effective Strategy"],
                label="Prompt Type",
                value="Community-Preferred Strategy",
                info="Community sentiment vs data-backed effectiveness"
            )
            
            with gr.Row():
                with gr.Column():
                    goal_input = gr.Textbox(
                        label="Goal",
                        placeholder="e.g., Maximize treasury growth while maintaining liquidity",
                        lines=3
                    )
                    strategy_type = gr.Dropdown(
                        choices=["Token Burn", "Treasury Diversification", "Liquidity Incentives", 
                                "Staking Rewards", "Redistribution", "Savings/Reserve", "Yield Generation"],
                        label="Strategy Type",
                        value="Treasury Diversification"
                    )
                    time_horizon = gr.Radio(
                        choices=["Short-term (< 3 months)", "Medium-term (3-12 months)", "Long-term (> 1 year)"],
                        label="Time Horizon",
                        value="Long-term (> 1 year)"
                    )
                
                with gr.Column():
                    tone = gr.Dropdown(
                        choices=["Cooperative", "Analytical", "Persuasive", "Transparent", "Visionary"],
                        label="Tone",
                        value="Analytical"
                    )
                    stakeholders = gr.Textbox(
                        label="Target Stakeholders",
                        placeholder="e.g., Token holders, governance participants",
                        lines=2
                    )
                    evaluation_metric = gr.Dropdown(
                        choices=["Voter Turnout", "TVL Growth", "Token Price Stability", 
                                "Treasury Runway", "Community Engagement", "Volatility Reduction", "ROI"],
                        label="Evaluation Metric",
                        value="TVL Growth"
                    )
            
            generate_prompt_btn = gr.Button("Generate Prompt", variant="primary", size="lg")
            prompt_output = gr.Textbox(
                label="Generated Prompt", 
                lines=20, 
                show_copy_button=True
            )
            
            generate_prompt_btn.click(
                fn=generate_prompt_builder,
                inputs=[strategy_type, goal_input, time_horizon, tone, stakeholders, evaluation_metric],
                outputs=prompt_output
            )
        
        # Tab 3: Strategy Research
        with gr.TabItem("Strategy Research"):
            gr.Markdown("""
            ### Discover Real-Effective Strategies
            Generate research prompts to discover data-backed strategies independent of community perception.
            """)
            
            analysis_context_input = gr.Textbox(
                label="Analysis Context",
                placeholder="Paste analysis results from 'Upload & Analyze' tab...",
                lines=10
            )
            
            research_btn = gr.Button("Generate Research Prompt", variant="primary", size="lg")
            research_output = gr.Textbox(
                label="Research Prompt", 
                lines=18, 
                show_copy_button=True
            )
            
            research_btn.click(
                fn=generate_real_effective_prompt,
                inputs=[analysis_context_input],
                outputs=research_output
            )
            
            gr.Markdown("*Use this prompt with GPT-4/Claude for deep strategy analysis.*")
        
        # Tab 4: Community Persuasion
        with gr.TabItem("Community Persuasion"):
            gr.Markdown("""
            ### Bridge Effective Strategies with Community Preferences
            Generate messaging to help community adopt data-backed strategies.
            """)
            
            with gr.Row():
                with gr.Column():
                    effective_strat_input = gr.Textbox(
                        label="Real-Effective Strategies",
                        placeholder="Strategies showing measurable success...",
                        lines=8
                    )
                with gr.Column():
                    community_pref_input = gr.Textbox(
                        label="Community Preferences",
                        placeholder="Current community-preferred strategies...",
                        lines=8
                    )
            
            persuasion_btn = gr.Button("Generate Persuasion Prompt", variant="primary", size="lg")
            persuasion_output = gr.Textbox(
                label="Persuasion Prompt", 
                lines=18, 
                show_copy_button=True
            )
            
            persuasion_btn.click(
                fn=generate_persuasion_prompt,
                inputs=[effective_strat_input, community_pref_input],
                outputs=persuasion_output
            )
        
        # Tab 5: Chat Assistant
        with gr.TabItem("Chat Assistant"):
            gr.Markdown("""
            ### Interactive AI Assistant
            Ask questions about DAO treasury strategies and proposal analysis.
            """)
            
            chatbot = gr.ChatInterface(
                respond,
                type="messages",
                additional_inputs=[
                    gr.Textbox(
                        value="You are an AI assistant helping DAO contributors analyze treasury proposals and generate prompts for new proposals. Focus on structured summaries, identifying effective strategies, detecting conflicts, and suggesting prompts for external LLMs, including both community-preferred and data-backed real-effective strategies. Consider community engagement, voting outcomes, and historical performance data.",
                        label="System message",
                        lines=4
                    ),
                    gr.Slider(minimum=1, maximum=2048, value=512, step=1, label="Max new tokens"),
                    gr.Slider(minimum=0.1, maximum=4.0, value=0.7, step=0.1, label="Temperature"),
                    gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.95,
                        step=0.05,
                        label="Top-p (nucleus sampling)",
                    ),
                ],
                examples=[
                    ["How do I analyze voting patterns?"],
                    ["What makes a treasury proposal effective?"],
                    ["How to detect conflicts of interest?"],
                    ["What metrics track treasury health?"],
                    ["How to persuade community on data-backed strategies?"]
                ],
                cache_examples=False,
            )
    
    gr.Markdown("""
    ---
    ### How to Use:
    
    **⚠️ IMPORTANT: Authentication Setup Required**
    
    This Space requires a Hugging Face token to work. Choose ONE of these options:
    
    **Option 1: Set Environment Variable (Recommended for Space owners)**
    1. Go to your Space Settings → Variables and secrets
    2. Add a new secret: Name = `HF_TOKEN`, Value = your HF token
    3. Get your token from: https://huggingface.co/settings/tokens
    4. Restart the Space
    
    **Option 2: OAuth Login (For public Spaces with OAuth enabled)**
    1. Click "Sign in with Hugging Face" button at the top
    2. This requires OAuth to be configured in Space settings
    
    **Option 3: Local Development**
    ```bash
    export HF_TOKEN=your_token_here
    python app.py
    ```
    
    ---
    
    ### Features:
    
    1. **Upload & Analyze**: Upload DAO files or paste text for AI analysis
    2. **Prompt Builder**: Create prompts for external LLMs (no auth needed)
    3. **Strategy Research**: Generate data-backed research prompts
    4. **Community Persuasion**: Bridge strategies with preferences
    5. **Chat Assistant**: Interactive guidance
    
    **Formats:** .txt (proposals), .csv (voting/discussions), .json (structured data)
    
    ---
    
    Built for Jupiter DAO on Solana | Powered by Hugging Face
    """)

if __name__ == "__main__":
    demo.launch()
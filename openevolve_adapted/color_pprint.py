import re
import textwrap

# ANSI color codes
COLORS = {
    'red': '\033[91m',
    'green': '\033[92m',
    'yellow': '\033[93m',
    'blue': '\033[94m',
    'magenta': '\033[95m',
    'cyan': '\033[96m',
    'white': '\033[97m',
    'reset': '\033[0m',
    'bold': '\033[1m',
    'underline': '\033[4m',
}

# Color formatting helper
def color_print(text, color='white', bold=False, underline=False):
    color_code = COLORS.get(color, COLORS['white'])
    bold_code = COLORS['bold'] if bold else ''
    underline_code = COLORS['underline'] if underline else ''
    reset_code = COLORS['reset']
    return f"{bold_code}{underline_code}{color_code}{text}{reset_code}"


def fancy_box_text(original_system_prompt, optimized_system_prompt, title=None, max_width=None, min_width=60):
    """
    Pretty text box with auto-adjusting width.
    
    Args:
    - original_system_prompt: original system prompt
    - optimized_system_prompt: optimized system prompt
    - title: optional title
    - max_width: maximum width; if None, detect terminal width
    - min_width: minimum width
    """
    # ANSI colors and styles
    CYAN = '\033[96m'
    BOLD = '\033[1m'
    RESET = '\033[0m'
    PURPLE = '\033[95m'
    BLUE = '\033[94m'

    # Get terminal width
    def get_terminal_width():
        try:
            import os
            return os.get_terminal_size().columns
        except:
            return 120  # default width
    
    # If max_width is not specified, use terminal width
    if max_width is None:
        max_width = get_terminal_width()
    
    # Strip ANSI escapes to compute visible length
    def strip_ansi(text):
        ansi_escape = re.compile(r'\x1b\[[0-9;]*m')
        return ansi_escape.sub('', text)
    
    def visible_length(text):
        return len(strip_ansi(text))
    
    # Wrapping helper
    def wrap_text_line(prefix, content, available_width):
        """Wrap text while preserving prefix styling."""
        clean_prefix = strip_ansi(prefix)
        prefix_length = len(clean_prefix)
        
        wrapped_lines = []
        
        if not content:
            # If there's no content, return prefix only
            wrapped_lines.append(prefix)
        else:
            # Wrap content using textwrap
            content_lines = textwrap.wrap(content, width=available_width - prefix_length)
            
            # Build styled lines
            for i, line in enumerate(content_lines):
                if i == 0:
                    # First line: prefix + content
                    wrapped_lines.append(f"{prefix}{line}")
                else:
                    # Following lines: align with spaces + content
                    wrapped_lines.append(f"{' ' * prefix_length}{line}")
        
        return wrapped_lines
    
    # Prefix labels
    original_prefix = f"{BOLD}{PURPLE}Original System Prompt:{RESET} "
    optimized_prefix = f"{BOLD}{BLUE}Optimized System Prompt:{RESET} "
    
    # Compute available content width (account for borders/padding)
    border_overhead = 4  # border and left/right spaces
    available_width = min(max_width, get_terminal_width()) - border_overhead
    
    # Enforce minimum width
    available_width = max(available_width, min_width)
    
    # Original prompt
    original_lines = wrap_text_line(original_prefix, original_system_prompt, available_width)
    
    # Optimized prompt
    optimized_lines = wrap_text_line(optimized_prefix, optimized_system_prompt, available_width)
    
    # Separator
    separator_prefix = strip_ansi(original_prefix)
    separator_length = len(separator_prefix)
    separator_line = "─" * (available_width - separator_length)
    
    # Build all lines
    all_lines = []
    all_lines.extend(original_lines)
    all_lines.append(" " * separator_length + separator_line)
    all_lines.extend(optimized_lines)
    
    # Compute max visible length
    max_visible_length = max(visible_length(line) for line in all_lines)
    
    # Cap to available width
    max_visible_length = min(max_visible_length, available_width)
    
    # If there is a title, adjust width
    if title:
        title_text = f"{BOLD}{CYAN}{title}{RESET}"
        title_visible_len = visible_length(title_text)
        if title_visible_len + 4 > max_visible_length:  # include border and spaces
            max_visible_length = min(available_width, title_visible_len + 4)
    
    # Borders
    border_width = max_visible_length + 2
    top_border = f"╔{'═' * border_width}╗"
    bottom_border = f"╚{'═' * border_width}╝"
    
    # Title in the top border (if provided)
    if title:
        title_text = f"{BOLD}{CYAN}{title}{RESET}"
        title_visible_len = visible_length(title_text)
        
        # Ensure the title fits inside the border
        if title_visible_len + 4 <= border_width:
            title_padding = border_width - title_visible_len - 2
            left_padding = title_padding // 2
            right_padding = title_padding - left_padding
            top_border = f"╔{'═' * left_padding} {title_text} {'═' * right_padding}╗"
        else:
            # Title too long; put it on a separate line
            all_lines.insert(0, title_text.center(border_width))
            max_visible_length = max(max_visible_length, title_visible_len)
    
    # Build boxed text
    boxed_lines = []
    boxed_lines.append(top_border)
    
    for line in all_lines:
        current_len = visible_length(line)
        if current_len < max_visible_length:
            # Pad with spaces for alignment
            padded_line = line + ' ' * (max_visible_length - current_len)
        else:
            padded_line = line
        
        boxed_lines.append(f"║ {padded_line} ║")
    
    boxed_lines.append(bottom_border)
    
    return '\n'.join(boxed_lines)
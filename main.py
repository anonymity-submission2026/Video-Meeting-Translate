import os
from dotenv import load_dotenv
from tasks.method_a import MethodA
from tasks.method_b import MethodB
from tasks.method_c import MethodC

# Load environment variables
load_dotenv()

def main():
    """Main entry point that dispatches to the appropriate method based on environment variable."""
    
    # Get the method selection from environment variable
    method_selection = os.getenv('METHOD', '').lower().strip()
    
    if not method_selection:
        print("Error: METHOD environment variable is required.")
        print("Please set METHOD to 'a', 'b', or 'c' in your .env file.")
        return
    
    # Validate method selection
    if method_selection not in ['a', 'b', 'c']:
        print(f"Error: Invalid METHOD value '{method_selection}'.")
        print("METHOD must be 'a', 'b', or 'c'.")
        return
    
    # Dispatch to the appropriate method class
    try:
        if method_selection == 'a':
            method = MethodA()
        elif method_selection == 'b':
            method = MethodB()
        elif method_selection == 'c':
            method = MethodC()
        
        method.run()
        
    except Exception as e:
        print(f"❌ Fatal error running Method {method_selection.upper()}: {str(e)}")

if __name__ == "__main__":
    main()
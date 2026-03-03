"""
Base class for poker bots compatible with PyPokerEngine
"""

class CountingBot:
    """Base class for counting/tracking bots in PyPokerEngine"""
    
    def __init__(self):
        self.uuid = None
    
    def declare_action(self, valid_actions, hole_card, round_state):
        """
        Declare an action for the bot.
        
        Args:
            valid_actions: List of valid actions
            hole_card: List of hole cards
            round_state: Current game state
            
        Returns:
            Tuple of (action_name, amount)
        """
        raise NotImplementedError
    
    def receive_game_start_message(self, game_info):
        """Receive game start notification"""
        pass
    
    def receive_round_start_message(self, round_count, hole_card, seats):
        """Receive round start notification"""
        pass
    
    def receive_street_start_message(self, street, round_state):
        """Receive street start notification"""
        pass
    
    def receive_game_update_message(self, action, round_state):
        """Receive game update notification"""
        pass
    
    def receive_round_result_message(self, winners, hand_info, round_state):
        """Receive round result notification"""
        pass

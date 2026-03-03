import random
import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import IntEnum


# SECTION 1: CARD REPRESENTATION


RANKS = "23456789TJQKA"
SUITS = "CDHS"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}

def card(rank: str, suit: str) -> int:
    """Encode a card as an integer 0-51."""
    return RANK_VAL[rank] * 4 + SUITS.index(suit)

def card_from_str(s: str) -> int:
    """Parse '2c', 'Ah', 'Td' etc."""
    return card(s[0].upper(), s[1].upper())

def cards_from_list(lst: List[str]) -> List[int]:
    return [card_from_str(s) for s in lst]

def card_to_str(c: int) -> str:
    return RANKS[c // 4] + SUITS[c % 4]

def card_to_int(card_str: str) -> int:
    """Tournament bot compatible card conversion."""
    rank = RANKS.index(card_str[1].upper())
    suit = SUITS.index(card_str[0].upper())
    return rank * 4 + suit

FULL_DECK = list(range(52))


# SECTION 2: HAND EVALUATOR

class HandRank(IntEnum):
    HIGH_CARD      = 1
    ONE_PAIR       = 2
    TWO_PAIR       = 3
    THREE_OF_KIND  = 4
    STRAIGHT       = 5
    FLUSH          = 6
    FULL_HOUSE     = 7
    FOUR_OF_KIND   = 8
    STRAIGHT_FLUSH = 9

def _rank(c): 
    return c // 4

def _suit(c): 
    return c % 4

def evaluate_5(cards):
    """Fast evaluation of exactly 5 cards."""
    ranks = sorted([c // 4 for c in cards], reverse=True)
    suits = [c % 4 for c in cards]
    counts = defaultdict(int)
    for r in ranks:
        counts[r] += 1
    values = sorted(counts.values(), reverse=True)
    is_flush = len(set(suits)) == 1
    unique = sorted(set(ranks), reverse=True)
    is_straight = False
    if len(unique) >= 5 and unique[0] - unique[4] == 4:
        is_straight = True
    if values[0] == 4: 
        return 8
    if values[0] == 3 and values[1] == 2: 
        return 7
    if is_flush: 
        return 6
    if is_straight: 
        return 5
    if values[0] == 3: 
        return 4
    if values[0] == 2 and values[1] == 2: 
        return 3
    if values[0] == 2: 
        return 2
    return 1

def evaluate_hand(cards: List[int]) -> Tuple[int, List[int]]:
    """
    Evaluate best 5-card hand from 5-7 cards.
    Returns best score (integer rank).
    """
    best = 0
    n = len(cards)
    if n <= 5:
        return evaluate_5(cards)
    
    for i in range(n):
        for j in range(i+1, n):
            for k in range(j+1, n):
                for l in range(k+1, n):
                    for m in range(l+1, n):
                        score = evaluate_5([cards[i], cards[j], cards[k], cards[l], cards[m]])
                        if score > best:
                            best = score
    return best

def evaluate_hand_detailed(cards: List[int]) -> Tuple[int, List[int]]:
    """Advanced evaluation with tiebreakers."""
    best = (0, [])
    n = len(cards)
    if n <= 5:
        combo = cards
        score = _eval5_detailed(combo)
        return score
    
    for combo in itertools.combinations(cards, 5):
        score = _eval5_detailed(list(combo))
        if score > best:
            best = score
    return best

def _eval5_detailed(cards: List[int]) -> Tuple[int, List[int]]:
    """Detailed 5-card evaluation with tiebreaker info."""
    ranks = sorted([_rank(c) for c in cards], reverse=True)
    suits = [_suit(c) for c in cards]
    is_flush   = len(set(suits)) == 1
    is_straight, straight_high = _check_straight(ranks)

    rank_counts = defaultdict(int)
    for r in ranks:
        rank_counts[r] += 1
    count_groups = sorted(rank_counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    counts = [c for _, c in count_groups]
    rank_order = [r for r, _ in count_groups]

    if is_straight and is_flush:
        return (HandRank.STRAIGHT_FLUSH, [straight_high])
    if counts[0] == 4:
        return (HandRank.FOUR_OF_KIND, rank_order)
    if counts[0] == 3 and counts[1] == 2:
        return (HandRank.FULL_HOUSE, rank_order)
    if is_flush:
        return (HandRank.FLUSH, ranks)
    if is_straight:
        return (HandRank.STRAIGHT, [straight_high])
    if counts[0] == 3:
        return (HandRank.THREE_OF_KIND, rank_order)
    if counts[0] == 2 and counts[1] == 2:
        return (HandRank.TWO_PAIR, rank_order)
    if counts[0] == 2:
        return (HandRank.ONE_PAIR, rank_order)
    return (HandRank.HIGH_CARD, ranks)

def _check_straight(sorted_ranks: List[int]) -> Tuple[bool, int]:
    """Check for straights including wheel."""
    unique = sorted(set(sorted_ranks), reverse=True)
    # Wheel: A-2-3-4-5
    if set([12, 0, 1, 2, 3]).issubset(set(unique)):
        return True, 3  # 5-high straight
    for i in range(len(unique) - 4):
        window = unique[i:i+5]
        if window[0] - window[4] == 4 and len(set(window)) == 5:
            return True, window[0]
    return False, 0


# SECTION 3: MONTE CARLO EQUITY ENGINE

def estimate_equity(hole, board, opponents, sims):
    """
    Monte Carlo equity estimation.
    hole, board, opponents: lists of card ints
    sims: number of simulations
    Returns float in [0, 1]
    """
    # if wins > sims * 0.85:
    #    break
    # if wins + (sims - i) < sims * 0.15:
    #    break
    wins = 0
    ties = 0
    known = set(hole + board)
    deck = [c for c in FULL_DECK if c not in known]
    
    cards_needed = 5 - len(board)
    
    for _ in range(sims):
        random.shuffle(deck)
        idx = 0
        
        # Deal remaining community cards
        community = board + deck[idx:idx+cards_needed]
        idx += cards_needed
        
        my_score = evaluate_hand(hole + community)
        opp_best = 0
        
        for _ in range(opponents):
            if idx + 2 > len(deck):
                break
            opp = deck[idx:idx+2]
            idx += 2
            score = evaluate_hand(opp + community)
            if score > opp_best:
                opp_best = score
        
        if my_score > opp_best: 
            wins += 1
        elif my_score == opp_best: 
            ties += 1
    
    return (wins + 0.5*ties) / sims if sims > 0 else 0.0



# SECTION 4: OPPONENT MODELER


@dataclass
class OpponentStats:
    """Per-opponent statistics updated every hand."""
    hands_seen:       int   = 0
    vpip:             int   = 0
    pfr:              int   = 0
    aggression_bets:  int   = 0
    aggression_calls: int   = 0
    showdown_hands:   list  = field(default_factory=list)
    fold_to_3bet:     int   = 0
    faced_3bet:       int   = 0

    @property
    def vpip_pct(self) -> float:
        return self.vpip / self.hands_seen if self.hands_seen else 0.25

    @property
    def pfr_pct(self) -> float:
        return self.pfr / self.hands_seen if self.hands_seen else 0.15

    @property
    def aggression_factor(self) -> float:
        denom = self.aggression_calls or 1
        return self.aggression_bets / denom

    @property
    def fold_to_3bet_pct(self) -> float:
        return self.fold_to_3bet / self.faced_3bet if self.faced_3bet else 0.55

    def classify(self) -> str:
        """Classify opponent style."""
        v, p = self.vpip_pct, self.pfr_pct
        if v < 0.20 and p < 0.12:
            return "nit"
        if v < 0.28 and p > 0.18:
            return "tag"
        if v > 0.40 and p < 0.15:
            return "calling_station"
        if v > 0.35 and p > 0.25:
            return "lag"
        return "fish"


class OpponentModeler:
    def __init__(self):
        self.stats: Dict[str, OpponentStats] = defaultdict(OpponentStats)

    def record_vpip(self, player_id: str):
        self.stats[player_id].vpip += 1

    def record_pfr(self, player_id: str):
        self.stats[player_id].pfr += 1

    def record_new_hand(self, player_id: str):
        self.stats[player_id].hands_seen += 1

    def record_bet(self, player_id: str):
        self.stats[player_id].aggression_bets += 1

    def record_call(self, player_id: str):
        self.stats[player_id].aggression_calls += 1

    def record_3bet_faced(self, player_id: str, folded: bool):
        self.stats[player_id].faced_3bet += 1
        if folded:
            self.stats[player_id].fold_to_3bet += 1

    def get(self, player_id: str) -> OpponentStats:
        return self.stats[player_id]

    def classify(self, player_id: str) -> str:
        return self.stats[player_id].classify()


# SECTION 5: HAND STRENGTH EVALUATION

def chen_score(hole):
    """Chen formula for preflop hand strength."""
    ranks = sorted([c//4 for c in hole], reverse=True)
    suited = (hole[0]%4 == hole[1]%4)
    gap = ranks[0] - ranks[1]
    score = ranks[0] + 2
    if ranks[0] == ranks[1]: 
        score += 6
    if suited: 
        score += 2
    if gap == 0: 
        score += 1
    elif gap == 1: 
        score += 0
    elif gap == 2: 
        score -= 1
    else: 
        score -= 2
    return score


# SECTION 6: PRE-FLOP STRATEGY

OPEN_RAISE_THRESHOLD_EP  = 8.0
OPEN_RAISE_THRESHOLD_MP  = 7.0
OPEN_RAISE_THRESHOLD_LP  = 5.5
OPEN_RAISE_THRESHOLD_BB  = 4.0

def preflop_decision(hole_cards, position_type, pot, to_call, bb_size,
                     num_players, opponent_modeler=None, raiser_id=None):
    """Pre-flop decision logic."""
    score = chen_score(hole_cards)
    threshold_map = {
        'EP': OPEN_RAISE_THRESHOLD_EP,
        'MP': OPEN_RAISE_THRESHOLD_MP,
        'LP': OPEN_RAISE_THRESHOLD_LP,
        'CO': OPEN_RAISE_THRESHOLD_LP,
        'BTN': OPEN_RAISE_THRESHOLD_LP - 0.5,
        'SB': OPEN_RAISE_THRESHOLD_MP,
        'BB': OPEN_RAISE_THRESHOLD_BB,
    }
    threshold = threshold_map.get(position_type, OPEN_RAISE_THRESHOLD_MP)

    if raiser_id and opponent_modeler:
        style = opponent_modeler.classify(raiser_id)
        if style == "nit":
            threshold += 1.5
        elif style in ("calling_station", "fish"):
            threshold -= 1.0
        elif style == "lag":
            threshold -= 0.5

    if to_call == 0:
        if score >= threshold:
            raise_to = bb_size * (3 if position_type in ('LP','BTN','CO') else 2.5)
            return 'raise', raise_to
        return 'check', 0

    pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0 else 1
    if score >= threshold + 2:
        raise_to = to_call * 3
        return 'raise', raise_to
    if score >= threshold - 1 and pot_odds < 0.35:
        return 'call', to_call
    return 'fold', 0


# SECTION 7: POST-FLOP STRATEGY

def compute_pot_odds(to_call: float, pot: float) -> float:
    """Compute pot odds."""
    return to_call / (pot + to_call) if (pot + to_call) > 0 else 1.0

def optimal_bet_size(equity: float, pot: float, street: str) -> float:
    """Determine optimal bet size based on equity."""
    if equity > 0.80:
        return pot * 0.85
    if equity > 0.65:
        return pot * 0.60
    if equity > 0.50:
        return pot * 0.40
    if street == 'river' and equity > 0.35:
        return pot * 0.65
    return 0

def gto_bluff_frequency(bet_size: float, pot: float) -> float:
    """GTO bluff frequency."""
    total = bet_size + pot
    return bet_size / total if total > 0 else 0.33

def should_bluff(equity: float, bet_size: float, pot: float,
                 street: str, board_texture: str) -> bool:
    """Determine bluff frequency."""
    freq = gto_bluff_frequency(bet_size, pot)
    dice = random.random()
    
    if equity > 0.30 and street in ('flop', 'turn'):
        return dice < 0.75
    
    good_bluff_boards = board_texture in ('paired', 'dry', 'monotone')
    if good_bluff_boards and street == 'river':
        return dice < freq
    
    return False

def classify_board(community_cards: List[int]) -> str:
    """Classify board texture."""
    if not community_cards:
        return 'preflop'
    ranks = [_rank(c) for c in community_cards]
    suits = [_suit(c) for c in community_cards]
    rank_counts = defaultdict(int)
    for r in ranks:
        rank_counts[r] += 1

    if max(rank_counts.values()) >= 2:
        return 'paired'
    if len(set(suits)) == 1:
        return 'monotone'
    suit_counts = defaultdict(int)
    for s in suits:
        suit_counts[s] += 1
    if max(suit_counts.values()) >= 3:
        return 'flush_draw'
    rank_range = max(ranks) - min(ranks)
    if rank_range <= 4:
        return 'connected'
    return 'dry'

def postflop_decision(
    hole_cards:      List[int],
    community_cards: List[int],
    pot:             float,
    to_call:         float,
    my_stack:        float,
    street:          str,
    num_opponents:   int,
    simulations:     int = 800,
    opponent_stats:  Optional[OpponentStats] = None,
    is_aggressor:    bool = False,
) -> Tuple[str, float]:
    """Post-flop decision engine."""
    equity  = estimate_equity(hole_cards, community_cards, num_opponents, simulations)
    pot_odds = compute_pot_odds(to_call, pot)
    board   = classify_board(community_cards)
    spr     = my_stack / pot if pot > 0 else 99

    equity_needed = pot_odds + (0.05 * max(0, num_opponents - 1))

    opp_ag_factor = 1.5
    if opponent_stats:
        opp_ag_factor = opponent_stats.aggression_factor
        if opponent_stats.classify() == 'calling_station':
            if equity > 0.55 and to_call == 0:
                bet = optimal_bet_size(equity, pot, street)
                return 'bet', bet
            if to_call > 0 and equity > equity_needed:
                return 'call', to_call
            return 'fold', 0

    if spr < 2.0 and equity > 0.58:
        return 'allin', my_stack

    if to_call == 0:
        bet = optimal_bet_size(equity, pot, street)
        if bet > 0:
            return 'bet', min(bet, my_stack)
        if should_bluff(equity, pot * 0.60, pot, street, board):
            return 'bet', min(pot * 0.60, my_stack)
        return 'check', 0

    if equity >= 0.75:
        raise_to = to_call * 2.5 + pot * 0.5
        return 'raise', min(raise_to, my_stack)

    if equity >= equity_needed:
        return 'call', to_call

    implied_odds_boards = board in ('connected', 'flush_draw')
    if implied_odds_boards and equity > pot_odds - 0.08 and street != 'river':
        return 'call', to_call

    if opp_ag_factor > 3.0 and equity > pot_odds - 0.10:
        return 'call', to_call

    return 'fold', 0


# SECTION 8: SHORT-STACK PUSH/FOLD

def short_stack_push_fold(hole_cards: List[int], stack_bb: float,
                          position_type: str, num_players: int) -> str:
    """Push/fold for short stacks (< 15BB)."""
    score = chen_score(hole_cards)
    
    if stack_bb <= 5:
        return 'push' if score >= 4 else 'fold'
    if stack_bb <= 10:
        thresh = 6.5 + (num_players - 2) * 0.3
        return 'push' if score >= thresh else 'fold'
    if stack_bb <= 15:
        thresh = 7.5 + (num_players - 2) * 0.3
        return 'push' if score >= thresh else 'fold'
    return 'normal'


# SECTION 9: GAME STATE

@dataclass
class GameState:
    """Universal game state representation."""
    hole_cards:      List[str]
    community_cards: List[str]
    pot:             float
    to_call:         float
    my_stack:        float
    bb_size:         float
    position:        str
    street:          str
    num_opponents:   int
    is_aggressor:    bool = False
    raiser_id:       Optional[str] = None
    active_players:  List[str] = field(default_factory=list)


# SECTION 10: MAIN BOT CLASS (CountingBot-compatible)


class CountingBotBase:
    """Base class for competition compatibility."""
    
    def __init__(self):
        self.uuid = None
    
    def declare_action(self, valid_actions, hole_card, round_state):
        raise NotImplementedError
    
    def receive_game_start_message(self, game_info):
        pass
    
    def receive_round_start_message(self, round_count, hole_card, seats):
        pass
    
    def receive_street_start_message(self, street, round_state):
        pass
    
    def receive_game_update_message(self, action, round_state):
        pass
    
    def receive_round_result_message(self, winners, hand_info, round_state):
        pass


class Bot(CountingBotBase):
    """
    Main competition bot with dual interface:
    1. CountingBot-compatible (via declare_action)
    2. Framework-style (via decide method)
    """
    
    def __init__(self):
        super().__init__()
        self.modeler = OpponentModeler()
        self.hand_history = []
        self.total_hands = 0

    def declare_action(self, valid_actions, hole_card, round_state):
        """
        CountingBot-compatible interface.
        Returns (action_name, amount)
        """
        try:
            street = round_state['street']
            board_cards = round_state.get('community_card', [])
            pot = round_state['pot']['main']['amount']
            seats = round_state['seats']

            me = next(s for s in seats if s['uuid'] == self.uuid)
            stack = me['stack']
            bb = round_state['small_blind_amount'] * 2

            call_action = next(a for a in valid_actions if a['action'] == 'call')
            to_call = call_action.get('amount', 0)
            if isinstance(to_call, dict):
                to_call = to_call.get('min', 0)

            raise_action = next(a for a in valid_actions if a['action'] == 'raise')
            min_raise = raise_action['amount']['min']
            max_raise = raise_action['amount']['max']

            hole = [card_to_int(c) for c in hole_card]
            board = [card_to_int(c) for c in board_cards]

            active = sum(1 for s in seats if s['state'] == 'participating') - 1
            stack_bb = stack / bb if bb > 0 else 50

            # --- Short Stack Push/Fold ---
            if street == 'preflop' and stack_bb <= 12:
                if chen_score(hole) >= 10:
                    return 'raise', int(stack)
                return 'fold', 0

            # --- Preflop Strategy ---
            if street == 'preflop':
                score = chen_score(hole)
                if to_call == 0:
                    if score >= 9:
                        amt = max(min_raise, bb*3)
                        return 'raise', int(min(amt, max_raise))
                    return 'check', 0
                else:
                    if score >= 11:
                        amt = max(min_raise, to_call*3)
                        return 'raise', int(min(amt, max_raise))
                    if score >= 8:
                        return 'call', int(to_call)
                    return 'fold', 0

            # --- Postflop ---
            if street == 'flop':
                sims = 120
            elif street == 'turn':
                sims = 180
            else:
                sims = 250
            equity = estimate_equity(hole, board, active, sims)
            pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0 else 1
            spr = stack / pot if pot > 0 else 10

            # Value Raise
            if equity > 0.75 and to_call > 0:
                amt = max(min_raise, pot*0.8)
                return 'raise', int(min(amt, max_raise))

            # Call if profitable
            if to_call > 0 and equity > pot_odds:
                return 'call', int(to_call)

            # Bet when checked to
            if to_call == 0:
                if equity > 0.6:
                    amt = max(min_raise, pot*0.6)
                    return 'raise', int(min(amt, max_raise))
                # GTO bluff frequency
                bluff_freq = (min_raise / (min_raise + pot)) if pot > 0 else 0.3
                if random.random() < bluff_freq and equity > 0.25:
                    return 'raise', int(min(min_raise, max_raise))
                return 'check', 0

            return 'fold', 0

        except Exception:
            return 'fold', 0

    def decide(self, gs: GameState) -> Tuple[str, float]:
        """
        Framework-style interface.
        Returns (action, amount)
        """
        hole  = cards_from_list(gs.hole_cards)
        board = cards_from_list(gs.community_cards)
        stack_bb = gs.my_stack / gs.bb_size if gs.bb_size > 0 else 99

        if stack_bb <= 15 and gs.street == 'preflop':
            decision = short_stack_push_fold(
                hole, stack_bb, gs.position, gs.num_opponents + 1)
            if decision == 'push':
                return ('allin', gs.my_stack)
            elif decision == 'fold':
                return ('fold', 0)

        if gs.street == 'preflop':
            action, amount = preflop_decision(
                hole, gs.position, gs.pot, gs.to_call,
                gs.bb_size, gs.num_opponents + 1,
                self.modeler, gs.raiser_id)
            return self._clamp(action, amount, gs)

        opp_stats = None
        if gs.raiser_id:
            opp_stats = self.modeler.get(gs.raiser_id)

        action, amount = postflop_decision(
            hole, board, gs.pot, gs.to_call,
            gs.my_stack, gs.street, gs.num_opponents,
            simulations=1000,
            opponent_stats=opp_stats,
            is_aggressor=gs.is_aggressor)

        return self._clamp(action, amount, gs)

    def on_player_vpip(self, player_id: str):
        self.modeler.record_vpip(player_id)

    def on_player_raise(self, player_id: str):
        self.modeler.record_bet(player_id)
        self.modeler.record_pfr(player_id)

    def on_player_call(self, player_id: str):
        self.modeler.record_call(player_id)

    def on_new_hand(self, player_ids: List[str]):
        self.total_hands += 1
        for pid in player_ids:
            self.modeler.record_new_hand(pid)

    def on_showdown(self, player_id: str, hole_cards: List[str]):
        stats = self.modeler.get(player_id)
        stats.showdown_hands.append(hole_cards)

    def on_3bet_faced(self, player_id: str, folded: bool):
        self.modeler.record_3bet_faced(player_id, folded)

    def _clamp(self, action: str, amount: float, gs: GameState) -> Tuple[str, float]:
        """Enforce stack limits and min-raise rules."""
        if action in ('fold', 'check'):
            return action, 0
        if action == 'allin':
            return 'allin', gs.my_stack
        amount = min(amount, gs.my_stack)
        amount = max(amount, gs.to_call)
        if amount >= gs.my_stack * 0.95:
            return 'allin', gs.my_stack
        return action, round(amount, 2)

    def get_opponent_summary(self) -> Dict[str, str]:
        """Return classification of all tracked opponents."""
        return {pid: stats.classify()
                for pid, stats in self.modeler.stats.items()}


# SECTION 11: PLATFORM ADAPTER

class PlatformAdapter:
    """Adapter for different competition platforms."""
    
    def __init__(self):
        self.bot = Bot()

    def handle_action_request(self, payload: dict) -> dict:
        """Handle action request from platform."""
        gs = self._parse(payload)
        action, amount = self.bot.decide(gs)
        return self._format(action, amount)

    def _parse(self, p: dict) -> GameState:
        """Parse platform payload to GameState."""
        return GameState(
            hole_cards      = p.get('hole_cards', p.get('my_cards', [])),
            community_cards = p.get('community_cards', p.get('board', [])),
            pot             = float(p.get('pot', p.get('pot_size', 0))),
            to_call         = float(p.get('to_call', p.get('call_amount', 0))),
            my_stack        = float(p.get('my_stack', p.get('stack', 1000))),
            bb_size         = float(p.get('big_blind', p.get('bb', 10))),
            position        = p.get('position', 'MP'),
            street          = p.get('street', p.get('round', 'preflop')),
            num_opponents   = int(p.get('num_opponents', p.get('active_players', 2))),
            is_aggressor    = bool(p.get('is_aggressor', False)),
            raiser_id       = p.get('last_raiser', p.get('raiser_id')),
            active_players  = p.get('players', []),
        )

    def _format(self, action: str, amount: float) -> dict:
        """Format response for platform."""
        return {
            'action': action,
            'amount': amount,
        }


# SECTION 12: DEMO & SELF-TEST

def run_demo():
    """Demo run across multiple scenarios."""
    print("=" * 60)
    print("  BetScript Combined Bot - Demo Run")
    print("=" * 60)

    bot = Bot()

    test_scenarios = [
        {
            "desc": "Pre-flop: Pocket Aces on BTN",
            "state": GameState(
                hole_cards=['Ah', 'As'], community_cards=[],
                pot=15, to_call=10, my_stack=1000, bb_size=10,
                position='BTN', street='preflop', num_opponents=3,
            )
        },
        {
            "desc": "Pre-flop: 72o in EP (trash hand)",
            "state": GameState(
                hole_cards=['7h', '2c'], community_cards=[],
                pot=15, to_call=0, my_stack=1000, bb_size=10,
                position='EP', street='preflop', num_opponents=5,
            )
        },
        {
            "desc": "Flop: Top set, dry board",
            "state": GameState(
                hole_cards=['Kh', 'Kd'], community_cards=['Ks', '3c', '7h'],
                pot=60, to_call=0, my_stack=940, bb_size=10,
                position='BTN', street='flop', num_opponents=2,
            )
        },
        {
            "desc": "Turn: Flush draw, facing bet",
            "state": GameState(
                hole_cards=['Ah', '8h'], community_cards=['2h', '5h', 'Kd', 'Jc'],
                pot=100, to_call=40, my_stack=500, bb_size=10,
                position='BB', street='turn', num_opponents=1,
            )
        },
        {
            "desc": "River: Weak hand, bluff spot",
            "state": GameState(
                hole_cards=['9c', '8c'], community_cards=['2h', '5h', 'Kd', 'Jc', '3s'],
                pot=120, to_call=0, my_stack=400, bb_size=10,
                position='BTN', street='river', num_opponents=1,
            )
        },
        {
            "desc": "Short stack (8BB): AJs - push or fold?",
            "state": GameState(
                hole_cards=['Ah', 'Jh'], community_cards=[],
                pot=15, to_call=10, my_stack=80, bb_size=10,
                position='BTN', street='preflop', num_opponents=2,
            )
        },
    ]

    for scenario in test_scenarios:
        gs = scenario["state"]
        action, amount = bot.decide(gs)
        hole_str = ', '.join(gs.hole_cards)
        board_str = ', '.join(gs.community_cards) if gs.community_cards else "-"

        if gs.community_cards:
            hole  = cards_from_list(gs.hole_cards)
            board = cards_from_list(gs.community_cards)
            eq = estimate_equity(hole, board, gs.num_opponents, sims=500)
            eq_str = f"{eq:.1%}"
        else:
            eq_str = f"Chen={chen_score(cards_from_list(gs.hole_cards)):.1f}"

        print(f"\n[SCENARIO] {scenario['desc']}")
        print(f"   Hole: [{hole_str}]  Board: [{board_str}]  Equity/Score: {eq_str}")
        print(f"   Pot: {gs.pot}  To Call: {gs.to_call}  Stack: {gs.my_stack}")
        print(f"   -> DECISION: {action.upper()}  amount={amount}")

    print("\n" + "=" * 60)
    print("  Demo complete. Bot is ready for competition.")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()

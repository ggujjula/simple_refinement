#![allow(non_snake_case)]
use vstd::prelude::*;

verus! {

use verus_state_machines_macros::tokenized_state_machine;
use vstd::cell::{CellId, PCell, PointsTo};
use vstd::multiset::Multiset;

use verus_state_machines_macros::case_on_init;
use verus_state_machines_macros::case_on_next;
use verus_state_machines_macros::state_machine;

pub enum ProducerState {
    Idle,  // local copy of tail
    Producing,
}

pub enum ConsumerState {
    Idle,  // local copy of head
    Consuming,
}


tokenized_state_machine!{
    #[verifier::reject_recursive_types(T)]
    SimpleMachine<T> {
        fields {
            #[sharding(variable)]
            pub inner: Multiset<T>,
        }

        init! {
            initialize() {
                init inner = Multiset::<T>::empty();
            }
        }

        transition! {
            insert(elem: T) {
                update inner = pre.inner.insert(elem);
            }
        }

        transition! {
            remove(elem: T) {
                require(pre.inner.contains(elem));
                update inner = pre.inner.remove(elem);
            }
        }

        transition! {
            noop() {
            }
        }

    }
}

tokenized_state_machine!{
    #[verifier::reject_recursive_types(T)]
    SimpleSeq<T> {
        fields {
            #[sharding(variable)]
            pub inner: Seq<T>,
        }

        init! {
            initialize() {
                init inner = Seq::<T>::empty();
            }
        }

        transition! {
            insert(elem: T) {
                update inner = pre.inner.push(elem);
            }
        }

        transition! {
            remove() {
                require(pre.inner.len() > 0);
                update inner = pre.inner.drop_first();
            }
        }

        transition! {
            noop() {
            }
        }

        pub open spec fn abs(s: SimpleSeq::State::<T>) -> SimpleMachine::State::<T> {
            SimpleMachine::State::<T> {
                inner: s.inner.to_multiset(),
            }
        }

        proof fn init_refines_init_with_macro(post: SimpleSeq::State::<T>) {
            requires(post.invariant() && SimpleSeq::State::init(post));
            ensures(SimpleMachine::State::init(Self::abs(post)));
            case_on_init!{post, SimpleSeq::<T> => {
                initialize() => {
                    reveal(SimpleSeq::State::init);
                    post.inner.to_multiset_ensures();
                    assert(post.inner.len() == 0);
                    assert(Self::abs(post).inner.is_empty());
                    assert(Self::abs(post).inner =~= Multiset::<T>::empty());
                    SimpleMachine::show::initialize(Self::abs(post));
                }
            }}
        }

        proof fn next_refines_next_with_macro(pre: SimpleSeq::State::<T>, post: SimpleSeq::State::<T>) {
            requires(
                pre.invariant() &&
                post.invariant() &&
                Self::abs(pre).invariant() &&
                SimpleSeq::State::next(pre, post));
            ensures(SimpleMachine::State::next(Self::abs(pre), Self::abs(post)));
            case_on_next!{pre, post, SimpleSeq::<T> => {
                insert(elem) => {
                    pre.inner.to_multiset_ensures();
                    post.inner.to_multiset_ensures();
                    assert(pre.inner.push(elem) =~= post.inner);
                    SimpleMachine::show::insert(Self::abs(pre), Self::abs(post), elem);
                }
                remove() => {
                    let elem = pre.inner.first();
                    pre.inner.to_multiset_ensures();
                    assert(pre.inner.remove(0).to_multiset() =~= pre.inner.to_multiset().remove(elem));
                    SimpleMachine::show::remove(Self::abs(pre), Self::abs(post), elem);
                }
                noop() => {
                    SimpleMachine::show::noop(Self::abs(pre), Self::abs(post));
                }
            }}
        }
    }
}

tokenized_state_machine!{
    #[verifier::reject_recursive_types(T)]
    BoundedSeq<T> {
        fields {
            #[sharding(constant)]
            pub capacity: nat,

            #[sharding(constant)]
            pub backing_cells: Seq<CellId>,

            #[sharding(storage_map)]
            pub inner: Map<nat, PointsTo<T>>,

            #[sharding(variable)]
            pub head: int,

            #[sharding(variable)]
            pub tail: int,

            #[sharding(variable)]
            pub producer: ProducerState,

            #[sharding(variable)]
            pub consumer: ConsumerState,
        }

        pub open spec fn len(&self) -> nat
            recommends
                0 <= self.head < self.capacity &&
                0 <= self.tail < self.capacity
        {
            if self.head <= self.tail {
                (self.tail - self.head) as nat
            } else {
                ((self.capacity - self.head) + (self.tail)) as nat
            }
        }

        pub open spec fn inc_wrap(n: nat, len: nat) -> nat
            recommends
                len > 0,
                n < len,
        {
            if n + 1 == len { 0 } else { n + 1 }
        }

        #[invariant]
        pub fn pointers_in_bounds(&self) -> bool {
            &&& 0 <= self.head < self.capacity
            &&& 0 <= self.tail < self.capacity
            &&& match (self.producer, self.consumer) {
                (ProducerState::Idle, ConsumerState::Idle) => {
                    true
                }
                (ProducerState::Producing, ConsumerState::Idle) => {
                    Self::inc_wrap(self.tail as nat, self.capacity) != self.head
                }
                (ProducerState::Idle, ConsumerState::Consuming) => {
                    self.head != self.tail
                }
                (ProducerState::Producing, ConsumerState::Consuming) => {
                    &&& self.head != self.tail
                    &&& Self::inc_wrap(self.tail as nat, self.capacity) != self.head
                }
            }
        }

        #[invariant]
        pub fn len_in_bounds(&self) -> bool {
            &&& 0 <= self.len() < self.capacity
        }

        pub open spec fn allocated(&self, i: int) -> bool
            recommends 0 <= i < self.capacity,
        {
            if self.head <= self.tail {
                self.head <= i < self.tail
            } else {
                i < self.tail || self.head <= i
            }
        }

        pub open spec fn checked_out(&self, i: int) -> bool {
            match (self.producer, self.consumer) {
                (ProducerState::Idle, ConsumerState::Idle) => {
                    false
                }
                (ProducerState::Producing, ConsumerState::Idle) => {
                    i == self.tail
                }
                (ProducerState::Idle, ConsumerState::Consuming) => {
                    i == self.head
                }
                (ProducerState::Producing, ConsumerState::Consuming) => {
                    i == self.head || i == self.tail
                }
            }
        }

        pub open spec fn storage_valid_at(&self, i: int) -> bool
        {
            if self.checked_out(i) {
                !self.inner.dom().contains(i as nat)
            } else if 0 <= i < self.capacity {
                &&& self.inner.dom().contains(i as nat)
                &&& self.inner[i as nat].id() == self.backing_cells[i]
                &&& if self.allocated(i) {
                    self.inner[i as nat].is_init()
                } else {
                    self.inner[i as nat].is_uninit()
                }
            } else {
                false
            }
        }

        #[invariant]
        pub fn storage_valid(&self) -> bool {
            forall |i : int| 0 <= i < self.capacity ==> self.storage_valid_at(i)
        }

        #[invariant]
        pub fn capacity_valid(&self) -> bool {
            &&& self.capacity > 0
            &&& self.capacity == self.backing_cells.len()
        }

        init! {
            initialize(cells: Seq<CellId>, storage: Map<nat, PointsTo<T>>) {
                require(cells.len() > 0);
                require(cells.len() == storage.len());
                require(storage.dom() =~= Set::<nat>::new(|n: nat| 0 <= n < cells.len()));
                require(forall |n: nat| storage.dom().contains(n) ==> (#[trigger]storage[n].is_uninit()));
                require(forall |n: nat| 0 <= n < cells.len() ==> #[trigger]cells[n as int] == storage[n].id());
                init capacity = cells.len();
                init backing_cells = cells;
                init inner = storage;
                init head = 0;
                init tail = 0;
                init producer = ProducerState::Idle;
                init consumer = ConsumerState::Idle;
            }
        }

        #[inductive(initialize)]
        fn initialize_inductive(post: Self, cells: Seq<CellId>, storage: Map<nat, PointsTo<T>>) { }

        transition! {
            insert_start() {
                require(pre.producer is Idle);
                require(Self::inc_wrap(pre.tail as nat, pre.capacity) != pre.head);
                let index = pre.tail as nat;
                withdraw inner -= [ index => let perm ] by {
                    assert(pre.storage_valid_at(pre.tail));
                };
                update producer = ProducerState::Producing;
                assert(0 <= index < pre.capacity) by {
                    assert(pre.pointers_in_bounds());
                };
                assert(pre.backing_cells[index as int] == perm.id() && perm.is_uninit()) by {
                    assert(!pre.allocated(index as int));
                    assert(pre.storage_valid_at(pre.tail));
                };

            }
        }

        transition! {
            insert_finish(perm: PointsTo<T>) {
                require(pre.producer is Producing);
                require(pre.backing_cells[pre.tail] == perm.id());
                require(perm.is_init());
                let index = pre.tail as nat;
                deposit inner += [ index => perm ] by {
                    assert(pre.storage_valid_at(pre.tail));
                };

                update tail = Self::inc_wrap(pre.tail as nat, pre.capacity) as int;
                update producer = ProducerState::Idle;
            }
        }

        transition! {
            consume_start() {
                require(pre.consumer is Idle);
                require(pre.head != pre.tail);
                let index = pre.head as nat;
                withdraw inner -= [ index => let perm ] by {
                    assert(pre.storage_valid_at(pre.head));
                };

                update consumer = ConsumerState::Consuming;

                assert(0 <= index < pre.capacity) by {
                    assert(pre.pointers_in_bounds());
                };
                assert(pre.backing_cells[index as int] == perm.id() && perm.is_init()) by {
                    assert(pre.allocated(index as int));
                    assert(pre.storage_valid_at(pre.head));
                };
            }
        }

        transition! {
            consume_finish(perm: PointsTo<T>) {
                require(pre.consumer is Consuming);
                let index = pre.head as nat;
                require(pre.backing_cells[index as int] == perm.id() && perm.is_uninit());
                deposit inner += [ index => perm ] by {
                    assert(pre.storage_valid_at(pre.head));
                };

                update head = Self::inc_wrap(pre.head as nat, pre.capacity) as int;
                update consumer = ConsumerState::Idle;
            }
        }

        #[inductive(insert_start)]
        fn insert_start_inductive(pre: Self, post: Self) {
            assert(forall | i : int| pre.storage_valid_at(i) ==> post.storage_valid_at(i));
        }


        #[inductive(insert_finish)]
        fn insert_finish_inductive(pre: Self, post: Self, perm: PointsTo<T>) {
            assert(forall | i : int| pre.storage_valid_at(i) ==> post.storage_valid_at(i));
        }

        #[inductive(consume_start)]
        fn consume_start_inductive(pre: Self, post: Self) {
            assert(forall | i : int| pre.storage_valid_at(i) ==> post.storage_valid_at(i));
        }

        #[inductive(consume_finish)]
        fn insert_consume_inductive(pre: Self, post: Self, perm: PointsTo<T>) {
            assert(forall | i : int| pre.storage_valid_at(i) ==> post.storage_valid_at(i));
        }

        pub open spec fn flatten_indicies(&self, head: int, tail: int) -> Seq<nat>
            recommends
            0 <= head < self.capacity,
            0 <= tail < self.capacity,
        {
            if head <= tail {
                Seq::new((tail - head) as nat, |i: int| (head + i) as nat)
            } else {
                Seq::new((self.capacity - head) as nat, |i: int| (head + i) as nat)
                    .add(Seq::new(tail as nat, |i: int| i as nat))
            }
        }

        pub open spec fn map_indicies_to_values(&self, i: Seq<nat>) -> Seq<T> {
            i.map_values(|n: nat| self.inner[n].value())
        }

        pub open spec fn abs(s: BoundedSeq::State::<T>) -> SimpleSeq::State::<T> {
            let inner = match (s.producer, s.consumer) {
                (ProducerState::Idle, ConsumerState::Idle) => {
                    s.map_indicies_to_values(s.flatten_indicies(s.head, s.tail))
                }
                (ProducerState::Producing, ConsumerState::Idle) => {
                    s.map_indicies_to_values(s.flatten_indicies(s.head, s.tail))
                }
                (ProducerState::Idle, ConsumerState::Consuming) => {
                    s.map_indicies_to_values(s.flatten_indicies(BoundedSeq::State::<T>::inc_wrap(s.head as nat, s.capacity) as int, s.tail))
                }
                (ProducerState::Producing, ConsumerState::Consuming) => {
                    s.map_indicies_to_values(s.flatten_indicies(BoundedSeq::State::<T>::inc_wrap(s.head as nat, s.capacity) as int, s.tail))
                }
            };
            SimpleSeq::State::<T> {
                inner
            }
        }

        proof fn init_refines_init_with_macro(post: BoundedSeq::State::<T>) {
            requires(post.invariant() && BoundedSeq::State::init(post));
            ensures(SimpleSeq::State::init(Self::abs(post)));
            case_on_init!{post, BoundedSeq::<T> => {
                initialize(cells, storage) => {
                    assert(Self::abs(post).inner =~= seq![]);
                    SimpleSeq::show::initialize(Self::abs(post));
                }
            }}
        }

        proof fn next_refines_next_with_macro(pre: BoundedSeq::State::<T>, post: BoundedSeq::State::<T>) {
            requires(
                pre.invariant() &&
                post.invariant() &&
                Self::abs(pre).invariant() &&
                BoundedSeq::State::next(pre, post));
            ensures(SimpleSeq::State::next(Self::abs(pre), Self::abs(post)));
            case_on_next!{pre, post, BoundedSeq::<T> => {
                insert_start() => {
                    let _ = BoundedSeq::take_step::insert_start(pre);
                    assert(Self::abs(pre) =~= Self::abs(post));
                    SimpleSeq::show::noop(Self::abs(pre), Self::abs(post));
                }
                insert_finish(perm) => {
                    let _ = BoundedSeq::take_step::insert_finish(pre, perm);
                    assert(Self::abs(pre).inner.push(perm.value()) =~= Self::abs(post).inner);
                    SimpleSeq::show::insert(Self::abs(pre), Self::abs(post), perm.value());
                }
                consume_start() => {
                    let _ = BoundedSeq::take_step::consume_start(pre);
                    assert(Self::abs(pre).inner.drop_first() =~= Self::abs(post).inner);
                    SimpleSeq::show::remove(Self::abs(pre), Self::abs(post));
                }
                consume_finish(perm) => {
                    let _ = BoundedSeq::take_step::consume_finish(pre, perm);
                    assert(Self::abs(pre) =~= Self::abs(post));
                    SimpleSeq::show::noop(Self::abs(pre), Self::abs(post));
                }
            }}
        }
    }


}



} // verus!

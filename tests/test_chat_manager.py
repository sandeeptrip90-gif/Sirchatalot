from sirchatalot.chat_manager import ChatManager
from sirchatalot.model_registry import ModelRegistry
from sirchatalot.memory import MemoryStore
from sirchatalot.persona import PersonaStore
from tests.conftest import make_config
from tests.test_agent import FakeEngine, text_result, tool_call_result


def make_manager(db, primary_script, cfg=None, **kwargs):
    cfg = cfg or make_config()
    registry = ModelRegistry(cfg, db)
    registry.engines['primary'] = FakeEngine(cfg.model_spec('primary'), primary_script)
    registry.engines['backup'] = FakeEngine(cfg.model_spec('backup'), [])
    return ChatManager(cfg, db, registry, **kwargs), registry


async def test_process_text_full_turn(db):
    manager, registry = make_manager(db, [text_result('greetings!')])
    outcome = await manager.process_text(1, 'hello')
    assert outcome.text == 'greetings!'
    # history persisted with the system message first
    history = await db.get_history(1)
    assert history[0]['role'] == 'system'
    assert history[-1] == {'role': 'assistant', 'content': 'greetings!'}
    # stats recorded with cost from spec prices (10 prompt * $1/M + 5 completion * $2/M)
    stats = await db.get_stats(1)
    assert stats['messages_sent'] == 1
    assert abs(stats['cost_usd'] - (10 * 1.0 + 5 * 2.0) / 1_000_000) < 1e-12


async def test_style_changes_system_message(db):
    cfg = make_config(styles={'Pirate': {
        'description': 'arr', 'system_message': 'You are a pirate.'}})
    persona = PersonaStore(db)
    await persona.save_persona({'styles': {'Pirate': {
        'description': 'arr', 'system_message': 'You are a pirate.'}}})
    manager, _ = make_manager(db, [text_result('arr'), text_result('arr again')],
                              cfg=cfg, persona=persona)
    assert await manager.set_style(1, 'Pirate')
    await manager.process_text(1, 'hi')
    history = await db.get_history(1)
    # Style prompt should be included in the system message
    assert 'You are a pirate.' in history[0]['content']
    assert not await manager.set_style(1, 'Ghost')


async def test_live_unified_prompt_uses_mongodb_persona_and_style(db):
    cfg = make_config(chat={'system_message': 'Legacy YAML prompt'}, styles={})
    persona = PersonaStore(db)
    await persona.save_persona({'styles': {'Friendly': {
        'description': 'Friendly', 'system_message': 'Be friendly.'}}})
    manager, registry = make_manager(
        db, [text_result('first'), text_result('second')], cfg=cfg,
        persona=persona)
    assert await manager.set_style(1, 'Friendly')
    await persona.save_persona({'name': 'Configured Name',
                                'master_prompt': 'Mongo prompt one'})
    await manager.process_text(1, 'hello')
    first_prompt = registry.engines['primary'].calls[0]['messages'][0]['content']
    assert 'Mongo prompt one' in first_prompt
    assert 'You are Configured Name' not in first_prompt
    assert 'Be friendly.' in first_prompt
    assert 'Legacy YAML prompt' not in first_prompt

    await persona.save_persona({'master_prompt': 'Mongo prompt two'})
    await manager.process_text(1, 'hello again')
    second_prompt = registry.engines['primary'].calls[1]['messages'][0]['content']
    assert 'Mongo prompt two' in second_prompt


async def test_private_memory_is_isolated_from_group_prompts_and_tools(db):
    cfg = make_config(memory={'max_items': 5})
    persona = PersonaStore(db)
    memory = MemoryStore(cfg.memory, db)
    await memory.save(81, 'private fact')
    manager, registry = make_manager(
        db, [text_result('group reply'), text_result('shared reply')], cfg=cfg,
        persona=persona, memory=memory)

    await manager.process_text(81, 'group question', scope='group')
    first_prompt = registry.engines['primary'].calls[0]['messages'][0]['content']
    first_tools = registry.engines['primary'].calls[0]['tools']
    assert 'private fact' not in first_prompt
    assert all(tool['function']['name'] != 'save_memory' for tool in (first_tools or []))

    await persona.save_personal({'isolated_private_memory': False})
    await manager.process_text(81, 'second group question', scope='group')
    second_prompt = registry.engines['primary'].calls[1]['messages'][0]['content']
    second_tools = registry.engines['primary'].calls[1]['tools']
    assert 'private fact' in second_prompt
    assert any(tool['function']['name'] == 'save_memory' for tool in second_tools)


async def test_delete_chat(db):
    manager, _ = make_manager(db, [text_result('x')])
    await manager.process_text(1, 'hi')
    assert await manager.delete_chat(1) is True
    assert await db.get_history(1) is None
    assert await manager.delete_chat(1) is False


async def test_second_turn_keeps_history(db):
    manager, registry = make_manager(db, [text_result('one'), text_result('two')])
    await manager.process_text(1, 'first')
    await manager.process_text(1, 'second')
    history = await db.get_history(1)
    roles = [m['role'] for m in history]
    assert roles == ['system', 'user', 'assistant', 'user', 'assistant']
    # the engine saw the persisted first exchange on the second call
    second_call = registry.engines['primary'].calls[1]['messages']
    assert any(m.get('content') == 'first' for m in second_call)


async def test_files_block_requires_grounded_company_answers(db):
    '''RAG prompt tells the model to verify company facts and admit gaps.'''
    manager, _ = make_manager(db, [])
    await db.upsert_file('1', 'acme.txt', 'Acme pricing', True)
    block = await manager._files_block(1)
    assert 'acme.txt' in block
    assert 'semantic search' in block.casefold()
    assert 'not confirmed' in block.casefold()
    assert 'inventing details' in block.casefold()
